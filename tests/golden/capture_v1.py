"""Capture the MoMQGE v1 golden reference that ``test_v1_byte_identity.py`` checks against.

DEVELOPER-ONLY SCRIPT -- never imported by the test suite. Run it once, from the repo root,
BEFORE any v2 edit lands::

    python3 tests/golden/capture_v1.py

It writes ``tests/golden/v1_reference.pt`` next to this file.

Why this exists
---------------

docs/04 §14.4 makes a numerical *promise*: the ternary and INT8 operators, the FP16 residual
stream, RMSNorm's FP32 reduction and the attention sublayer MUST NOT change in v2. A comment
saying so proves nothing. This script freezes the v1 behaviour so the promise becomes a set of
``torch.equal`` assertions that fail loudly when someone breaks them.

Where the protocol lives
------------------------

The seed, the fixed input batch, the name-keyed weight seeding and the hook targets all live in
:mod:`tests.golden.protocol`, which BOTH this script and the gate import. That is what lets the
script stay un-imported by the tests: sharing the *protocol* is necessary for the comparison to
mean anything, sharing the *capture code* would let a later edit here quietly redefine what the gate
asserts. The oracle is the ``.pt`` file, and re-running this script from anything other than the v1
tree would freeze the new behaviour and defeat the test.

What is captured, and why exactly these tensors
-----------------------------------------------

* ``frozen_param_sha256`` -- one hash per parameter whose name is in
  :data:`~tests.golden.protocol.FROZEN_PARAM_PREFIXES`, i.e. everything outside the expert/router
  path.
* ``blocks.<i>.*`` -- the five intermediates on the byte-identical path of one block: ``x_in``
  (block input), ``norm_attn_out``, ``attn_out``, ``residual_h``, ``norm_moe_out``.

  ``residual_h`` is captured with a forward-*pre* hook on ``norm_moe``: because
  ``TransformerBlock.forward`` computes ``h = x + self.attn(self.norm_attn(x), mask)`` and then
  calls ``self.moe(self.norm_moe(h))``, the tensor handed to ``norm_moe`` **is** ``h``. Nothing is
  reconstructed here, so the capture cannot introduce its own rounding.

  Each block is probed **directly**, with its own recorded ``x_in`` as the input, rather than only
  through the end-to-end forward. A block's ``x_in`` at depth depends on every upstream MoE output,
  and v2 legitimately changes those; probing per block keeps all four blocks' attention paths under
  test instead of collapsing to block 0.

* ``logits`` / ``ce`` / ``trainable_params`` -- v1 end-to-end anchors, recorded for the record.
  They are NOT asserted equal in v2: the total parameter count must grow (decision 2 sizes the MLP
  router at 99,978 params/layer against v1's 2,560) and the logits depend on expert outputs, which
  are the one thing v2 is allowed to change. The test checks them for shape/finiteness only.

MoE output is deliberately not frozen. Everything on the path *into* the MoE is.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# ``tests`` is excluded from the installed package and the repo is not installed editable, so the
# protocol import below only works when the repo root is on sys.path. pytest does that via
# ``pythonpath = ["."]``; a direct ``python3 tests/golden/capture_v1.py`` needs it done here, and it
# has to happen BEFORE the import for that invocation to resolve at all.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.golden.protocol import (  # noqa: E402 - the path bootstrap above must precede this
    BLOCK_CAPTURES,
    INPUT_IDS,
    REFERENCE_PATH,
    SEED,
    WEIGHT_SEED,
    build_seeded_model,
    is_frozen_param,
    register_block_capture_hooks,
    tensor_sha256,
)


def capture() -> dict:
    """Produce the full v1 reference payload.

    Returns:
        A dict ready to ``torch.save``: the frozen-parameter hashes, the per-block intermediates,
        the end-to-end logits/CE anchors and the parameter count.

    Raises:
        AssertionError: If a block produced none of :data:`BLOCK_CAPTURES`, which would mean the
            hook targets moved and the capture would silently under-freeze the model.
    """
    model = build_seeded_model()
    store: dict = {}
    handles = register_block_capture_hooks(model, store)
    ids = torch.tensor(INPUT_IDS, dtype=torch.long)
    try:
        with torch.no_grad():
            logits, _aux, _metrics = model(ids)
    finally:
        for handle in handles:
            handle.remove()

    for name, block_store in store.items():
        missing = [key for key in BLOCK_CAPTURES if key not in block_store]
        assert not missing, f"{name} is missing captures {missing}; the hook targets moved"

    frozen = {
        name: tensor_sha256(tensor)
        for name, tensor in model.state_dict().items()
        if is_frozen_param(name)
    }
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_trainable = sum(
        tensor.numel()
        for name, tensor in model.state_dict().items()
        if is_frozen_param(name) and isinstance(tensor, torch.Tensor)
    )
    # Next-token CE over the fixed input: position t is scored against token t + 1.
    ce = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1))

    return {
        "seed": SEED,
        "weight_seed": WEIGHT_SEED,
        "input_ids": ids,
        "frozen_param_sha256": frozen,
        "frozen_trainable_params": int(frozen_trainable),
        "trainable_params": int(trainable),
        "logits": logits.detach().cpu().clone(),
        "ce": ce.detach().cpu().clone(),
        "blocks": store,
    }


def main() -> None:
    """Capture the reference and write it to :data:`REFERENCE_PATH`."""
    reference = capture()
    torch.save(reference, REFERENCE_PATH)
    print(f"wrote {REFERENCE_PATH}")
    print(f"  frozen params     : {len(reference['frozen_param_sha256'])}")
    print(f"  frozen trainable  : {reference['frozen_trainable_params']:,}")
    print(f"  total trainable   : {reference['trainable_params']:,}")
    print(f"  logits shape      : {tuple(reference['logits'].shape)}")
    print(f"  ce                : {float(reference['ce']):.9f}")
    print(f"  blocks captured   : {len(reference['blocks'])}")


if __name__ == "__main__":
    main()
