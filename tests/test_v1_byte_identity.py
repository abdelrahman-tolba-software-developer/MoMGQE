"""The v1 byte-identity gate: proofs, not assertions, of docs/04 §14.4's frozen path.

docs/04 §14.4 permits v2 to change exactly one code path -- the *expert weight* path -- and demands
that everything else stay numerically identical: the ternary and INT8 operators, the FP16 residual
stream, RMSNorm's FP32 reduction and the attention sublayer. This module turns that promise into
``torch.equal`` checks against ``v1_reference.pt``.

Run ``python3 tests/golden/capture_v1.py`` to regenerate the reference. It must have been captured
from the v1 tree; re-running it after a v2 edit would freeze the new behaviour and defeat the test.

CPU only, deliberately: ``torch.index_add`` in the v1 dispatch loop has no guaranteed accumulation
order on CUDA, so a bit-identity claim off CPU would be flaky rather than meaningful.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.golden.protocol import (  # noqa: E402 - path bootstrap must precede the import
    BLOCK_CAPTURES,
    INPUT_IDS,
    REFERENCE_PATH,
    build_seeded_model,
    is_frozen_param,
    tensor_sha256,
)

# NOTE: no module-level ``torch.set_grad_enabled(False)`` here. It is a global mutation of the
# process and would leak into every other test module in the same pytest run; each probe below
# opens its own ``torch.no_grad()`` instead.


def _load_reference() -> dict:
    """Load the frozen v1 reference.

    Returns:
        The payload written by ``capture_v1.py``.

    Raises:
        AssertionError: If the reference file is missing, so the gate cannot silently degrade to a
            no-op pass.
    """
    assert REFERENCE_PATH.exists(), (
        f"{REFERENCE_PATH} is missing; regenerate it from the v1 tree with "
        "python3 tests/golden/capture_v1.py"
    )
    # weights_only=True: the file holds tensors and plain scalars only, never pickled callables.
    return torch.load(REFERENCE_PATH, weights_only=True, map_location="cpu")


REFERENCE = _load_reference()


@pytest.fixture(scope="module")
def model() -> torch.nn.Module:
    """A v2-current model with name-seeded weights, matching the reference's seeding.

    Returns:
        The reference-geometry ``MoMQGE`` on CPU in ``eval()`` mode.
    """
    built = build_seeded_model()
    assert built.training is False
    return built


def test_reference_is_self_consistent() -> None:
    """Check the reference file describes the geometry the tests assume.

    A stale or hand-edited reference would make every other assertion here vacuous, so its shape
    contract is validated before any comparison is trusted.
    """
    assert REFERENCE["input_ids"].shape == torch.Size((len(INPUT_IDS), len(INPUT_IDS[0])))
    assert len(REFERENCE["blocks"]) == 4, "the reference geometry is 4 blocks"
    for name, block in REFERENCE["blocks"].items():
        assert set(block) == set(BLOCK_CAPTURES), f"{name} captured {sorted(block)}"
    assert is_frozen_param("blocks.0.attn.q_proj.weight")
    assert is_frozen_param("tok_emb.weight")
    # Both router spellings -- v1's `gate` and v2's `net.<i>` -- must sit OUTSIDE the frozen set:
    # the router geometry is chartered to change, and a frozen-list that accidentally captured it
    # would make `test_frozen_parameter_set_is_unchanged` fail for the wrong reason.
    assert not is_frozen_param("blocks.0.moe.router.gate.weight")
    assert not is_frozen_param("blocks.0.moe.router.net.0.weight")
    assert not is_frozen_param("blocks.0.moe.router.net.4.bias")
    assert not is_frozen_param("precision.alpha")
    assert not is_frozen_param("blocks.0.moe.experts.0.gate.weight")
    # Four blocks x (4 attention projections + 2 norms) + embedding + final norm + head = 27.
    assert len(REFERENCE["frozen_param_sha256"]) == 4 * (4 + 2) + 3


def test_capture_script_is_not_imported_by_the_suite() -> None:
    """Plan §0 requires ``capture_v1.py`` be dev-only and NOT imported by tests.

    The reason is a specific failure mode, not tidiness: if the gate imported the capture code, then
    editing that code would change what the gate asserts, and the v1 oracle would stop being an
    external reference. Only :mod:`tests.golden.protocol` -- the seed, the input batch, the name-keyed
    seeding, the hook targets -- may be shared, because those have to agree on both sides for the
    comparison to describe one experiment.

    Two checks, because either alone can pass by accident:

    * no test file imports the script -- resolved through the AST, so a lazy in-function import
      counts just as much as a top-level one;
    * the module is absent from ``sys.modules``, i.e. nothing imported it at collection time either.

    ``ast`` rather than a text scan: this very file mentions the script by name in its docstrings and
    in the regeneration command, so a substring search would flag itself as the offender.
    """
    imported_by = []
    for path in sorted(Path(__file__).resolve().parent.glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").endswith("capture_v1"):
                imported_by.append(path.name)
            elif isinstance(node, ast.Import):
                if any(alias.name.endswith("capture_v1") for alias in node.names):
                    imported_by.append(path.name)
    assert not imported_by, f"test modules import the dev-only capture script: {imported_by}"
    assert "tests.golden.capture_v1" not in sys.modules


def test_frozen_parameter_set_is_unchanged(model: torch.nn.Module) -> None:
    """Assert v2 exposes exactly v1's frozen parameter names, with v1's shapes and values.

    Args:
        model: The name-seeded current model.

    Why the *name set* is part of the claim: an extra parameter hiding inside ``attn`` or a norm
    (a bias, a scale buffer promoted to a Parameter) would change the path while leaving the
    recorded hashes of the old names untouched.
    """
    present = {name for name in model.state_dict() if is_frozen_param(name)}
    expected = set(REFERENCE["frozen_param_sha256"])
    assert present == expected, (
        f"the frozen parameter set changed: added {sorted(present - expected)}, "
        f"removed {sorted(expected - present)}"
    )
    # Bytes recorded from the v1 tree, so this comparison is not circular.
    state = model.state_dict()
    for name, digest in REFERENCE["frozen_param_sha256"].items():
        assert state[name].shape.numel() > 0, f"{name} degenerated to an empty tensor"
        assert tensor_sha256(state[name]) == digest, (
            f"frozen parameter {name} changed numerically, in shape or in dtype"
        )


def test_frozen_trainable_param_count_is_unchanged(model: torch.nn.Module) -> None:
    """Assert the non-expert, non-router parameter budget is bit-stable in count as well as value.

    Args:
        model: The name-seeded current model.

    Note on the plan's "total trainable parameter count": the *total* cannot be the invariant. v2
    replaces ``router.gate`` (2,560 params) with a three-layer MLP (99,978 by decision 2) and adds
    the controller's ``alpha`` (40 by decision 6), so the total MUST grow or the architecture change
    has not happened. What must stay fixed is the count on the frozen path, checked here; the v1
    total is recorded in the reference and asserted only to have grown by the documented amount.
    """
    frozen_count = sum(
        tensor.numel() for name, tensor in model.state_dict().items() if is_frozen_param(name)
    )
    assert frozen_count == REFERENCE["frozen_trainable_params"]
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # The delta is EXACT, not a bound, because both sides of it are arithmetic rather than measured:
    #   router:  (99,978 - 2,560) params/layer x 4 layers = 389,672   (plan decision 2)
    #   controller:            40 params, one [E, 4] alpha, model-level (plan decision 6)
    # Any other parameter appearing or disappearing on the frozen path moves this number.
    expected_delta = 4 * (99_978 - 2_560) + 40
    assert total == REFERENCE["trainable_params"] + expected_delta, (
        f"trainable count moved by {total - REFERENCE['trainable_params']}, expected "
        f"{expected_delta} (router growth + the controller's alpha)"
    )


@pytest.mark.parametrize("block_index", range(len(INPUT_IDS)))
def test_attention_and_norm_path_is_bit_identical(model: torch.nn.Module, block_index: int) -> None:
    """Replay each block's pre-MoE path and require bit equality with v1.

    Args:
        model: The name-seeded current model.
        block_index: Which block to probe; each is fed its own recorded ``x_in`` so upstream MoE
            drift cannot mask or manufacture a difference.

    Covers, per block: ``RMSNorm`` (FP32 variance reduction), the four INT8-fake-quantized
    projections, RoPE rotation, the causal softmax, the output projection, the residual add and the
    second norm.
    """
    key = f"block_{block_index}"
    golden = REFERENCE["blocks"][key]
    block = model.blocks[block_index]

    captured: dict = {}

    def _post(name):
        def hook(module, args, output):
            captured[name] = output.detach().cpu().clone()

        return hook

    def _pre(name):
        def hook(module, args):
            captured[name] = args[0].detach().cpu().clone()

        return hook

    handles = [
        block.norm_attn.register_forward_pre_hook(_pre("x_in")),
        block.norm_attn.register_forward_hook(_post("norm_attn_out")),
        block.attn.register_forward_hook(_post("attn_out")),
        block.norm_moe.register_forward_pre_hook(_pre("residual_h")),
        block.norm_moe.register_forward_hook(_post("norm_moe_out")),
    ]
    try:
        with torch.no_grad():
            # The block signature requires the model-level [E, 4] table. Passing the live controller's
            # probabilities does not soften the claim: every capture below is taken BEFORE the MoE
            # sublayer runs, so none of them can depend on `precision_probs`. That independence is
            # asserted directly in `test_frozen_path_ignores_the_precision_table`.
            block(golden["x_in"], precision_probs=model.precision.probabilities())
    finally:
        for handle in handles:
            handle.remove()

    assert captured["x_in"].shape == golden["x_in"].shape
    assert torch.equal(captured["x_in"], golden["x_in"]), "the block input did not reach norm_attn intact"
    for name in ("norm_attn_out", "attn_out", "residual_h", "norm_moe_out"):
        assert torch.equal(captured[name], golden[name]), (
            f"{key}.{name} is not byte-identical to v1 (max abs diff "
            f"{(captured[name] - golden[name]).abs().max().item():g})"
        )


def _capture_pre_moe(model: torch.nn.Module, block_index: int, probs: torch.Tensor) -> dict:
    """Run one block with ``probs`` and return its four pre-MoE intermediates.

    Args:
        model: The name-seeded current model.
        block_index: Which block to probe.
        probs: The ``[E, 4]`` precision table handed to the block.

    Returns:
        ``{name: cpu tensor}`` for ``norm_attn_out``, ``attn_out``, ``residual_h``, ``norm_moe_out``.
    """
    block = model.blocks[block_index]
    captured: dict = {}

    def _post(name):
        def hook(module, args, output):
            captured[name] = output.detach().cpu().clone()

        return hook

    def _pre(name):
        def hook(module, args):
            captured[name] = args[0].detach().cpu().clone()

        return hook

    handles = [
        block.norm_attn.register_forward_hook(_post("norm_attn_out")),
        block.attn.register_forward_hook(_post("attn_out")),
        block.norm_moe.register_forward_pre_hook(_pre("residual_h")),
        block.norm_moe.register_forward_hook(_post("norm_moe_out")),
    ]
    try:
        with torch.no_grad():
            block(REFERENCE["blocks"][f"block_{block_index}"]["x_in"], precision_probs=probs)
    finally:
        for handle in handles:
            handle.remove()
    return captured


def test_frozen_path_ignores_the_precision_table(model: torch.nn.Module) -> None:
    """Strengthen the gate: the pre-MoE path is invariant to the precision table, the MoE is not.

    Args:
        model: The name-seeded current model.

    ``test_attention_and_norm_path_is_bit_identical`` compares against v1 with ONE table. If v2 had
    accidentally leaked ``precision_probs`` into the attention or norm path, that comparison could
    still pass whenever the table happens to match the one used at capture time. Sweeping three
    structurally different tables -- one-hot INT8, one-hot INT2 and uniform -- and demanding bit
    equality across all of them makes the leak impossible to hide, and checking that the block's
    OUTPUT does change keeps the sweep from being vacuous.
    """
    experts = model.precision.alpha.shape[0]
    all_int8 = torch.zeros(experts, 4)
    all_int8[:, 3] = 1.0
    all_int2 = torch.zeros(experts, 4)
    all_int2[:, 1] = 1.0
    uniform = torch.full((experts, 4), 0.25)

    for block_index in range(len(INPUT_IDS)):
        baselines = None
        for table in (all_int8, all_int2, uniform):
            captured = _capture_pre_moe(model, block_index, table)
            if baselines is None:
                baselines = captured
                continue
            for name, tensor in captured.items():
                assert torch.equal(tensor, baselines[name]), (
                    f"block_{block_index}.{name} depends on the precision table: the frozen path is "
                    "reading it"
                )
        # And the table does reach the experts, so the sweep above tested a live argument.
        with torch.no_grad():
            block = model.blocks[block_index]
            x_in = REFERENCE["blocks"][f"block_{block_index}"]["x_in"]
            out_int8 = block(x_in, precision_probs=all_int8)
            out_int2 = block(x_in, precision_probs=all_int2)
        assert not torch.equal(out_int8, out_int2), (
            f"block_{block_index} ignores precision_probs entirely -- the mixture is not wired in"
        )


def test_embedding_lookup_is_bit_identical(model: torch.nn.Module) -> None:
    """Assert the INT8 per-row embedding reproduces v1 exactly.

    Args:
        model: The name-seeded current model.

    This is the gate on :class:`QuantEmbedding`, which the plan leaves closed for edit.
    """
    with torch.no_grad():
        emb_out = model.tok_emb(REFERENCE["input_ids"])
    assert torch.equal(emb_out, REFERENCE["blocks"]["block_0"]["x_in"]), (
        "the embedding output feeding block 0 changed"
    )


def test_logits_and_loss_anchors_are_well_formed(model: torch.nn.Module) -> None:
    """Assert the end-to-end forward still produces finite logits and a finite CE.

    Args:
        model: The name-seeded current model.

    Equality with v1 is NOT claimed and must not be: the expert weight path is what v2 exists to
    change. Shape and finiteness are what this can honestly check, alongside a range guard that
    would catch a blown-up quantizer scale or a dead controller.
    """
    with torch.no_grad():
        logits, _losses, _metrics = model(REFERENCE["input_ids"])
    assert logits.shape == REFERENCE["logits"].shape, (
        f"logits shape {tuple(logits.shape)} != v1 {tuple(REFERENCE['logits'].shape)}"
    )
    assert torch.isfinite(logits).all(), "non-finite logits: a quantizer scale collapsed"
    ce = torch.nn.functional.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.size(-1)),
        REFERENCE["input_ids"][:, 1:].reshape(-1),
    )
    assert torch.isfinite(ce), "non-finite cross-entropy"
    # ln(8000) = 9.001 is the uniform-target value; a sane init sits near it at any precision.
    assert 6.0 < float(ce) < 13.0, f"CE {float(ce):.4f} is far from the untrained band"
