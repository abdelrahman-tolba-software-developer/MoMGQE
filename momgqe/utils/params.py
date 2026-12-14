"""Parameter and bit-budget accounting for MoMGQE.

Two different questions are answered here and MUST NOT be conflated:

* **Resident parameters** — everything that has to sit in memory, including experts that
  no token selected (docs/01 §10.2-§10.5).
* **Active parameters per token** — the subset a single token's forward pass touches
  (docs/01 §10.6).

Bit budgets are reported under one explicitly named convention at a time. The
information-theoretic figure (``log2(3) ≈ 1.585`` bits per ternary symbol) and the
physical packed figure (INT2 = 2 bits per ternary symbol) are different quantities and
MUST NOT be mixed into a single number (docs/04 §9.1).
"""

from __future__ import annotations

from typing import Literal

from torch import nn

from momgqe.config.schema import RunConfig

__all__ = [
    "active_parameters_per_token",
    "bit_budget",
    "count_parameters",
    "parameter_breakdown",
]

# Physical storage width of an INT8 expert weight: 8 bits, no ambiguity.
_INT8_BITS = 8.0
# Nominal width of a four-bit expert weight (variant B).
_FOUR_BIT_BITS = 4.0
# Key used for parameters owned directly by the root module rather than a submodule.
_ROOT_KEY = "_root_parameters"


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    """Count the parameters of a module.

    Args:
        module: The module to count.
        trainable_only: When ``True``, count only parameters with ``requires_grad``.

    Returns:
        The total number of scalar parameters.
    """
    return sum(
        p.numel() for p in module.parameters() if p.requires_grad or not trainable_only
    )


def parameter_breakdown(model: nn.Module) -> dict[str, int]:
    """Break the resident parameter count down by top-level submodule.

    Every parameter is counted, trainable or frozen, because the memory report
    (docs/08 §7.2) needs resident bytes rather than the optimized subset.

    Args:
        model: The model to inspect.

    Returns:
        A mapping of top-level submodule name to parameter count, plus a ``total`` key
        that always equals the full count. Parameters owned directly by ``model`` rather
        than by a child module appear under ``_root_parameters`` when non-zero.
    """
    breakdown: dict[str, int] = {}
    for name, child in model.named_children():
        breakdown[name] = count_parameters(child, trainable_only=False)

    direct = count_parameters(model, trainable_only=False) - sum(breakdown.values())
    if direct:
        breakdown[_ROOT_KEY] = direct

    breakdown["total"] = count_parameters(model, trainable_only=False)
    return breakdown


def active_parameters_per_token(cfg: RunConfig) -> dict[str, int]:
    """Return the per-token active parameter counts documented in docs/01 §10.6.

    Per layer the active set is shared attention (``4 * d * d`` for Q, K, V, O) plus the
    router (``d * E``) plus the ``k`` selected experts (``k * 3 * d * df`` for SwiGLU).
    The embedding lookup is a gather, so only ``~d`` values are touched per token, while
    the untied LM head (``V * d``) is fully active at the output.

    Args:
        cfg: The resolved run configuration.

    Returns:
        A mapping with the keys ``per_layer``, ``total_layers``, ``embedding_gather``,
        ``lm_head``, and ``total_active``. ``total_active`` adds the gather and the head
        to ``total_layers``; it is an accounting convenience, not a single fused tensor.
    """
    d = cfg.model.d_model
    d_ff = cfg.model.d_ff
    num_experts = cfg.moe.num_experts
    top_k = cfg.moe.top_k

    attention = 4 * d * d
    router = d * num_experts
    experts = top_k * 3 * d * d_ff
    per_layer = attention + router + experts
    total_layers = per_layer * cfg.model.n_layers
    embedding_gather = d
    lm_head = cfg.model.vocab_size * d

    return {
        "per_layer": per_layer,
        "total_layers": total_layers,
        "embedding_gather": embedding_gather,
        "lm_head": lm_head,
        "total_active": total_layers + embedding_gather + lm_head,
    }


def bit_budget(
    cfg: RunConfig,
    convention: Literal["physical", "theoretical"] = "physical",
) -> dict[str, float]:
    """Return the per-weight-position expert bit budget under one named convention.

    ``physical`` counts a ternary symbol as ``quantization.ternary_packed_bits`` bits
    (INT2 = 2 bits, the real container); ``theoretical`` counts it as
    ``quantization.ternary_nominal_bits`` bits (``log2(3) ≈ 1.585``, an information-rate
    lower bound). These are different quantities and MUST NOT be mixed into a single
    number; report one convention at a time (docs/04 §9.1, docs/08 §7.3).

    INT8 experts count 8 bits per weight under both conventions, because INT8 storage
    really is 8 bits wide.

    Args:
        cfg: The resolved run configuration.
        convention: Which ternary convention to apply.

    Returns:
        A mapping with:

        * ``budget`` — total bit-units per weight position of the configured expert pool;
        * ``precise_bit_units`` / ``ternary_bit_units`` — the two contributions;
        * ``precise_bits_per_weight`` / ``ternary_bits_per_weight`` — the per-weight
          figures used, which disclose the convention numerically;
        * ``all_ternary_experts`` — the all-ternary expert count that would match
          ``budget`` under the same convention;
        * ``all_4bit_experts`` — the all-4-bit expert count that would match ``budget``.

    Raises:
        ValueError: If ``convention`` is not ``"physical"`` or ``"theoretical"``.
    """
    if convention == "physical":
        ternary_bits = float(cfg.quantization.ternary_packed_bits)
    elif convention == "theoretical":
        ternary_bits = float(cfg.quantization.ternary_nominal_bits)
    else:
        raise ValueError(
            f"convention MUST be 'physical' or 'theoretical', got {convention!r}"
        )

    precise_units = cfg.moe.precise_experts * _INT8_BITS
    ternary_units = cfg.moe.ternary_experts * ternary_bits
    budget = precise_units + ternary_units

    return {
        "budget": budget,
        "precise_bit_units": precise_units,
        "ternary_bit_units": ternary_units,
        "precise_bits_per_weight": _INT8_BITS,
        "ternary_bits_per_weight": ternary_bits,
        "all_ternary_experts": budget / ternary_bits,
        "all_4bit_experts": budget / _FOUR_BIT_BITS,
    }
