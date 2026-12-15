"""The frozen capture protocol behind the v1 byte-identity gate.

docs/04 §14.4 permits v2 to change exactly one code path -- the *expert weight* path. Proving the
rest stayed identical needs two things that MUST agree: the developer script that wrote
``v1_reference.pt`` and the test that now reads it. This module is where they agree, so that
``capture_v1.py`` can stay a developer-only entry point that the test suite never imports (plan §0).

The split is deliberate:

* the **oracle** is the ``.pt`` file, not this module. Nothing here recomputes an expectation; the
  test compares live tensors against values that were frozen from the v1 tree.
* what IS shared is the *protocol*: the seed, the fixed input batch, the name-keyed weight seeding
  and the hook targets. If those drifted between capture and check, the gate would compare two
  different experiments and report a difference that the code never introduced.

Why the weights are re-seeded **by name** instead of left at the ``build_model`` init
------------------------------------------------------------------------------------

The obvious capture -- ``torch.manual_seed(1234)``, ``build_model``, forward -- cannot work as a
v1-vs-v2 gate, because it conflates two unrelated things. ``MoMQGE.__init__`` ends with
``self.apply(self._init_weights)``, which walks modules in registration order and draws from the
*global* RNG. v2 replaces the router's single ``nn.Linear(d, E)`` with a three-layer MLP and adds
the controller's ``alpha``, so it consumes a different amount of randomness. Every parameter
registered *after* the first MoE -- the attention weights of blocks 1..3 included -- therefore
lands on a different draw, and the comparison would fail for a reason that has nothing to do with
the numerics it is trying to protect.

So every parameter is overwritten here with a tensor derived from **its own name** (see
:func:`seeded_tensor`). Two models then hold bit-identical values for two identically-named
parameters no matter what else in the structure moved or in what order. The comparison measures the
code path, not the RNG stream.

CPU only, FP32 only, no autocast, ``model.eval()`` under ``torch.no_grad()``: ``torch.index_add``
has no guaranteed accumulation order on CUDA, so a bit-identity claim there would be flaky by
construction.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

SEED: int = 1234
"""Base seed of the capture, recorded in the reference file."""

WEIGHT_SEED: int = 20250107
"""Seed of the per-name generator that replaces ``build_model``'s initialization.

A private RNG is used so the values depend on the parameter *name* only, never on how much
randomness unrelated modules happened to consume.
"""

INPUT_IDS: tuple[tuple[int, ...], ...] = (
    (17, 231, 5, 88, 4, 1023, 7, 7, 45, 2, 999, 60),
    (3, 41, 900, 12, 12, 5, 300, 78, 2, 1, 64, 455),
    (500, 6, 24, 24, 91, 3, 777, 8, 15, 22, 22, 130),
    (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 800),
)
"""Fixed ``[4, 12]`` input batch; all values sit inside the reference ``vocab_size`` of 8000."""

REFERENCE_PATH: Path = Path(__file__).resolve().parent / "v1_reference.pt"

BLOCK_CAPTURES: tuple[str, ...] = (
    "x_in",
    "norm_attn_out",
    "attn_out",
    "residual_h",
    "norm_moe_out",
)
"""Names of the per-block intermediate tensors frozen in the reference file."""

FROZEN_PARAM_PREFIXES: tuple[str, ...] = (
    "tok_emb.weight",
    "ln_f.weight",
    "lm_head.weight",
    "norm_attn.weight",
    "norm_moe.weight",
    "attn.q_proj.weight",
    "attn.k_proj.weight",
    "attn.v_proj.weight",
    "attn.o_proj.weight",
)
"""Parameter-name suffixes v2 MUST leave numerically untouched.

Anything routed -- ``moe.router.*``, ``moe.experts.*``, ``precision.alpha`` -- is excluded on
purpose: those are the weights v2 is chartered to change.
"""

__all__ = [
    "BLOCK_CAPTURES",
    "FROZEN_PARAM_PREFIXES",
    "INPUT_IDS",
    "REFERENCE_PATH",
    "SEED",
    "WEIGHT_SEED",
    "apply_seeded_weights",
    "build_seeded_model",
    "is_frozen_param",
    "register_block_capture_hooks",
    "seeded_tensor",
    "tensor_sha256",
]


def is_frozen_param(name: str) -> bool:
    """Report whether ``name`` belongs to the byte-identical set.

    Args:
        name: A key of ``model.state_dict()``.

    Returns:
        ``True`` when the parameter must be bit-identical between v1 and v2.
    """
    return name.endswith(FROZEN_PARAM_PREFIXES)


def seeded_tensor(name: str, shape: torch.Size, dtype: torch.dtype) -> torch.Tensor:
    """Derive a deterministic tensor from ``name`` alone.

    Args:
        name: The parameter's ``state_dict`` key, so the value follows the name rather than the
            module construction order.
        shape: The parameter's shape.
        dtype: The parameter's dtype.

    Returns:
        A CPU tensor of ``shape``/``dtype`` filled from a name-keyed generator. The magnitude
        matches ``_init_weights``' ``std=0.02`` so the quantizers see a realistic weight
        distribution and no scale collapses to its epsilon floor.
    """
    gen = torch.Generator(device="cpu")
    # SHA-256 rather than Python's ``hash()``: the latter is salted per process by PYTHONHASHSEED.
    digest = hashlib.sha256(f"{WEIGHT_SEED}|{name}".encode("utf-8")).digest()
    gen.manual_seed(int.from_bytes(digest[:8], "big") & 0x7FFFFFFF)
    # Scaled Gaussian, matching the reference init's std and staying inside truncation bounds.
    value = torch.randn(tuple(shape), generator=gen, dtype=torch.float32).clamp_(-3.0, 3.0) * 0.02
    return value.to(dtype)


def apply_seeded_weights(model: torch.nn.Module) -> None:
    """Overwrite every parameter of ``model`` with its :func:`seeded_tensor` value, in place.

    Args:
        model: The module to reseed. Buffers (RoPE's cos/sin cache) are left alone: they are a
            pure function of the config, so they already agree across versions.
    """
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            target = params.get(name)
            if target is None:
                continue  # absent (a buffer, e.g. rope.inv_freq) -- deterministic already
            if not target.is_floating_point():
                continue
            target.copy_(seeded_tensor(name, target.shape, target.dtype))


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Fingerprint one tensor's shape, dtype and raw bytes.

    Args:
        tensor: The tensor to hash.

    Returns:
        Its hex SHA-256 digest.
    """
    cpu = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tuple(cpu.shape)).encode("utf-8"))
    digest.update(b"\x00")
    digest.update(str(cpu.dtype).encode("utf-8"))
    digest.update(b"\x00")
    digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


def register_block_capture_hooks(model: torch.nn.Module, store: dict) -> list:
    """Attach the forward hooks that record the byte-identical intermediates of every block.

    Args:
        model: A built :class:`~momqge.models.transformer.MoMQGE`.
        store: Mapping filled with ``{"block_<i>": {name: tensor}}`` entries.

    Returns:
        The hook handles, so the caller can remove them.
    """
    handles = []

    def _post(name: str, block_store: dict):
        def hook(module, args, output):  # noqa: ANN001 - torch's hook signature is untyped
            block_store[name] = output.detach().cpu().clone()

        return hook

    def _pre(name: str, block_store: dict):
        def hook(module, args):  # noqa: ANN001 - torch's hook signature is untyped
            block_store[name] = args[0].detach().cpu().clone()

        return hook

    for index, block in enumerate(model.blocks):
        block_store: dict = {}
        store[f"block_{index}"] = block_store
        handles.append(block.norm_attn.register_forward_pre_hook(_pre("x_in", block_store)))
        handles.append(block.norm_attn.register_forward_hook(_post("norm_attn_out", block_store)))
        handles.append(block.attn.register_forward_hook(_post("attn_out", block_store)))
        # The single argument to norm_moe IS the post-attention residual h, before MoE is added.
        handles.append(block.norm_moe.register_forward_pre_hook(_pre("residual_h", block_store)))
        handles.append(block.norm_moe.register_forward_hook(_post("norm_moe_out", block_store)))
    return handles


def build_seeded_model() -> torch.nn.Module:
    """Build the reference-geometry model on CPU and give it name-seeded weights.

    Returns:
        The model in ``eval()`` mode, FP32, CPU, with deterministic parameters.
    """
    from momqge.config.loader import load_config
    from momqge.models import build_model

    torch.manual_seed(SEED)
    model = build_model(load_config()).to("cpu")
    apply_seeded_weights(model)
    return model.eval()
