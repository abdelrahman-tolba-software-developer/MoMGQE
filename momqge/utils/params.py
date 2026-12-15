"""Parameter and bit-budget accounting for MoMQGE.

Two different questions are answered here and MUST NOT be conflated:

* **Resident parameters** — everything that has to sit in memory, including experts that
  no token selected (docs/01 §10.2-§10.5).
* **Active parameters per token** — the subset a single token's forward pass touches
  (docs/01 §10.6).

Bit budgets are reported under BOTH conventions side by side and never merged into one figure. The
information-theoretic figure (``log2(3) ~ 1.585`` bits per ternary symbol) and the physical packed
figure (INT2 = 2 bits per ternary symbol) are different quantities, and docs/04 §14.7 forbids mixing
them inside a single number -- so a caller that prints one of these must name the convention it used.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from torch import Tensor, nn

from momqge.config.schema import RunConfig
from momqge.quantization.ste import PRECISION_CHOICES, PRECISION_COSTS_THEORETICAL

__all__ = [
    "active_parameters_per_token",
    "bit_budget",
    "count_parameters",
    "parameter_breakdown",
]

# Physical storage width of an int8 expert weight: 8 bits, no ambiguity.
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

    Per layer the active set is shared attention (``4 * d * d`` for Q, K, V, O) plus the MLP router
    (``d*h1 + h1 + h1*h2 + h2 + h2*E + E``) plus the ``k`` selected experts (``k * 3 * d * df`` for
    SwiGLU). The embedding lookup is a gather, so only ``~d`` values are touched per token, while the
    untied LM head (``V * d``) is fully active at the output.

    v1 counted the router as ``d * E`` = 2,560. The v2 MLP router is 99,978 per layer at the reference
    geometry -- 39x larger, and now a visible share of the active set rather than a rounding error.

    Args:
        cfg: The resolved run configuration.

    Returns:
        A mapping with the keys ``per_layer``, ``total_layers``, ``embedding_gather``, ``lm_head``,
        ``router_per_layer`` and ``total_active``. ``total_active`` adds the gather and the head to
        ``total_layers``; it is an accounting convenience, not a single fused tensor. The controller's
        ``E * 4`` logits are deliberately absent: they are read once per step to build ``probs`` and do
        not scale with tokens.
    """
    d = cfg.model.d_model
    d_ff = cfg.model.d_ff
    num_experts = cfg.moe.num_experts
    top_k = cfg.moe.top_k
    hidden = cfg.moe.router_hidden
    hidden_2 = cfg.moe.router_hidden_2

    attention = 4 * d * d
    # Three linear layers, each with a bias: (in*out + out).
    router = (d * hidden + hidden) + (hidden * hidden_2 + hidden_2) + (hidden_2 * num_experts + num_experts)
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
        "router_per_layer": router,
        "total_active": total_layers + embedding_gather + lm_head,
    }


def bit_budget(
    cfg: RunConfig,
    precision_probs: Tensor | Sequence[Sequence[float]] | None = None,
) -> dict[str, float]:
    """Return the expert bit budget under BOTH cost conventions, side by side.

    Precision is learned, so the budget is a function of the controller's ``[E, 4]`` distribution
    rather than of a configured pool split. ``sum_e P(.|e) . costs`` is the SOFT (pre-hardening)
    expectation; after Stage-4 hardening ``P`` is one-hot and the same expression returns the exact
    realized cost, which is why one code path serves both stages.

    docs/04 §14.7: the physical vector ``[2, 2, 4, 8]`` counts the container a ternary symbol sits in,
    while the theoretical vector ``[1.585, 2, 4, 8]`` counts its information content. The two answer
    different questions and MUST NOT be combined, so both are returned and the caller names the one it
    reports. With no learned distribution available the uniform ``alpha = 0`` init is used, i.e. each
    expert at ``softmax(0) = 0.25`` over the four levels.

    Args:
        cfg: The resolved run configuration.
        precision_probs: The controller's ``[E, 4]`` probabilities. ``None`` uses the uniform
            step-0 distribution, which is the honest pre-training figure.

    Returns:
        A mapping with ``num_experts``, the two ``costs_*`` vectors serialized, ``budget_physical`` and
        ``budget_theoretical`` for the pool, the matching ``bits_per_weight_physical`` /
        ``bits_per_weight_theoretical`` averages, ``budget_target``, ``budget_gap_physical``, and the
        ``all_experts_*`` equivalent-pool counts computed PER CONVENTION so an equivalent-count claim
        always states which convention it belongs to.

    Raises:
        ValueError: If ``precision_probs`` is not shaped ``[E, 4]``.
    """
    num_experts = int(cfg.moe.num_experts)
    costs_physical = tuple(float(cost) for cost in cfg.moe.precision_costs)
    costs_theoretical = tuple(float(cost) for cost in PRECISION_COSTS_THEORETICAL)

    if precision_probs is None:
        weights: list[list[float]] = [[1.0 / len(PRECISION_CHOICES)] * len(PRECISION_CHOICES)] * num_experts
    else:
        # Normalized to plain rows rather than rebuilt as a tensor: this module reports numbers and
        # must not allocate device storage to do it.
        weights = (
            precision_probs.detach().float().tolist()
            if isinstance(precision_probs, Tensor)
            else [[float(value) for value in row] for row in precision_probs]
        )
        if not weights or any(len(row) != len(PRECISION_CHOICES) for row in weights):
            raise ValueError(
                f"precision_probs MUST be [E, {len(PRECISION_CHOICES)}], got a "
                f"{len(weights)}x{sorted({len(row) for row in weights})} structure"
            )
        if len(weights) != num_experts:
            raise ValueError(
                f"precision_probs covers {len(weights)} experts but config has num_experts={num_experts}"
            )

    def _total(costs: Iterable[float]) -> float:
        row = tuple(costs)
        return float(sum(sum(p * c for p, c in zip(probs_row, row)) for probs_row in weights))

    budget_physical = _total(costs_physical)
    budget_theoretical = _total(costs_theoretical)

    return {
        "num_experts": float(num_experts),
        # The vectors themselves, in PRECISION_CHOICES order, so a reader can tell which convention a
        # number belongs to without already knowing the schema.
        "costs_physical": [float(cost) for cost in costs_physical],
        "costs_theoretical": [float(cost) for cost in costs_theoretical],
        "budget_physical": budget_physical,
        "budget_theoretical": budget_theoretical,
        "bits_per_weight_physical": budget_physical / num_experts,
        "bits_per_weight_theoretical": budget_theoretical / num_experts,
        "budget_target": float(cfg.moe.precision_budget_target),
        "budget_gap_physical": budget_physical - float(cfg.moe.precision_budget_target),
        # Equivalent fixed-precision pools, one row per convention: never compare a physical
        # equivalent against a theoretical budget. Naming them `all_experts_<level>` rather than
        # `all_<level>_experts` keeps the v1 two-pool vocabulary out of the v2 key space entirely.
        "all_experts_ternary_physical": budget_physical / costs_physical[0],
        "all_experts_ternary_theoretical": budget_theoretical / costs_theoretical[0],
        "all_experts_int4": budget_physical / _FOUR_BIT_BITS,
        "all_experts_int8": budget_physical / _INT8_BITS,
    }
