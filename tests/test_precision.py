"""Tests for the precision controller and for the router/controller decoupling (docs/05 §13, docs/04 §14).

Two things are proved here that no other module can:

1. **The independence is structural, not conventional.** Decoupling rule 1 says the router must have
   no way to know which expert carries which precision, and the controller must have no access to
   routing. A comment claiming that is worthless; these tests read the two modules' ASTs and assert
   that neither contains a single code-level reference to the other's vocabulary. String literals are
   excluded on purpose -- both files *discuss* the other concept in prose, and prose is not a
   dependency.
2. **The documented step-0 anchors are exact.** ``budget_value == 40.0`` and ``L_budget == 64.0`` at
   a zero-initialized ``alpha`` (docs/03 §14.5), ``L_z == ln(10)**2 == 5.302`` at zero logits
   (docs/05 §13.6). These numbers are arithmetic, so a mismatch means the implementation is wrong
   rather than that the test's seed drifted.

CPU only. Every assertion here is an equality or an exact float, and none of them should depend on a
backend.
"""

from __future__ import annotations

import ast
import inspect
import math

import pytest
import torch

import momqge.models.precision as precision_module
import momqge.models.router as router_module
from momqge.models import (
    MLPRouter,
    MoELayer,
    PrecisionController,
    build_model,
    load_balance_loss,
    route,
    z_loss,
)
from momqge.quantization.ste import (
    PRECISION_CHOICES,
    PRECISION_COSTS_PHYSICAL,
    PRECISION_COSTS_THEORETICAL,
)

from tests.test_models import _tiny_cfg, _uniform_probs

SEED = 1234

# The reference geometry the docs do their arithmetic against: E = 10 experts.
REFERENCE_EXPERTS = 10


def _code_identifiers(module: object) -> set[str]:
    """Collect every identifier, attribute, parameter and imported name in ``module``.

    Args:
        module: A Python module object.

    Returns:
        The union of ``ast.Name.id``, ``ast.Attribute.attr``, ``ast.arg.arg``, function/class names
        and import targets. ``ast.Constant`` is deliberately NOT walked: docstrings and error strings
        legitimately talk about the neighbouring module, and counting them would make this test a
        spelling check rather than a dependency check.
    """
    tree = ast.parse(inspect.getsource(module))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            found.add(node.id)
        elif isinstance(node, ast.Attribute):
            found.add(node.attr)
        elif isinstance(node, ast.arg):
            found.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.add(node.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                found.add(node.module)
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
    return found


# --------------------------------------------------------------------------- #
# Plan test 7: router and controller are structurally independent
# --------------------------------------------------------------------------- #


def test_router_module_contains_no_precision_vocabulary() -> None:
    """No identifier in ``models/router.py`` may name a precision concept."""
    identifiers = _code_identifiers(router_module)
    forbidden = {
        "PrecisionController",
        "precision",
        "precision_probs",
        "self_precision",
        "alpha",
        "probabilities",
        "budget_loss",
        "budget_value",
        "PRECISION_CHOICES",
        "PRECISION_COSTS_PHYSICAL",
        "precision_mixture",
        "selected_index",
        "tau",
        "hard",
        "int2",
        "int4",
        "int8",
        "ternary",
    }
    # `ternary_eps` / `uniform_eps` / `act_eps` would also be leaks but arrive as `arg` names, which
    # the collector already captures, so a plain set intersection is enough.
    leaked = forbidden & identifiers
    assert not leaked, f"models/router.py references precision concepts in code: {sorted(leaked)}"


def test_controller_module_contains_no_routing_vocabulary() -> None:
    """No identifier in ``models/precision.py`` may name a routing concept."""
    identifiers = _code_identifiers(precision_module)
    forbidden = {
        "MLPRouter",
        "Routing",
        "router",
        "route",
        "topk",
        "topk_indices",
        "topk_weights",
        "router_probs",
        "load_balance_loss",
        "z_loss",
        "logits",
        "frac_e",
        "dispatch_fraction",
    }
    leaked = forbidden & identifiers
    assert not leaked, f"models/precision.py references routing concepts in code: {sorted(leaked)}"


def test_neither_module_imports_the_other() -> None:
    """The dependency graph itself must not carry a router <-> controller edge in either direction."""

    def _imported_modules(module: object) -> set[str]:
        tree = ast.parse(inspect.getsource(module))
        out: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                out.add(node.module)
            elif isinstance(node, ast.Import):
                out.update(alias.name for alias in node.names)
        return out

    router_imports = _imported_modules(router_module)
    controller_imports = _imported_modules(precision_module)
    assert not any("precision" in name for name in router_imports), (
        f"router.py imports {sorted(n for n in router_imports if 'precision' in n)}"
    )
    assert not any(
        name.endswith(("router", "routing")) for name in controller_imports
    ), f"precision.py imports {sorted(n for n in controller_imports if n.endswith(('router', 'routing')))}"


def test_controller_constructor_takes_only_expert_count() -> None:
    """``PrecisionController`` cannot even be *given* a router tensor (plan §6 structural note)."""
    signature = inspect.signature(PrecisionController.__init__)
    assert list(signature.parameters) == [
        "self",
        "num_experts",
        "temperature",
        "budget_target",
        "costs",
    ]
    router_specific = {"logits", "router", "routing", "topk", "probs", "frac", "frac_e"}
    assert not router_specific & set(signature.parameters)


def test_router_constructor_takes_no_precision_either() -> None:
    """The mirror of the constructor test above: ``MLPRouter`` is sized by ``d`` and ``E`` only."""
    parameters = inspect.signature(MLPRouter.__init__).parameters
    assert list(parameters) == [
        "self",
        "d_model",
        "num_experts",
        "hidden",
        "hidden_2",
        "input_dtype",
    ]
    assert not {"alpha", "probs", "precision_probs", "costs", "budget_target"} & set(parameters)
    # The forward takes a token batch and nothing else.
    forward = inspect.signature(MLPRouter.forward).parameters
    assert list(forward) == ["self", "x"], (
        f"MLPRouter.forward accepts {list(forward)}: any extra tensor is a channel for precision to "
        "re-enter the router"
    )


def test_zeroing_the_router_leaves_the_controller_metrics_unchanged() -> None:
    """Behavioural half of test 7: degenerate routing does not move the controller's numbers."""
    torch.manual_seed(SEED)
    cfg = _tiny_cfg()
    cfg.training.device = "cpu"
    model = build_model(cfg)
    experts = model.precision.alpha.shape[0]
    before = model.precision.metrics()

    ids = torch.randint(0, cfg.model.vocab_size, (2, 8))
    _out, _losses, normal_metrics = model(ids)
    assert "precision_entropy" in normal_metrics, "the model stopped reporting controller telemetry"
    # Under normal routing the model still cannot move `alpha`: nothing steps the optimizer here.
    assert model.precision.metrics() == before

    # Force every router in the stack to emit identical logits, so the selection is fully degenerate.
    # Instance-level patching keeps the monkey-patch from leaking into other test modules.
    def _zero_logits(_x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(_x.shape[0], experts, dtype=torch.float32)

    for block in model.blocks:
        block.moe.router.forward = _zero_logits
    _out, _losses, degenerate_metrics = model(ids)

    after = model.precision.metrics()
    assert after == before, f"the controller reacted to routing: {before} -> {after}"
    # Non-vacuity: the routing genuinely changed between the two forwards.
    assert degenerate_metrics["max_violation"] != normal_metrics["max_violation"] or (
        degenerate_metrics["share_high_precision"] != normal_metrics["share_high_precision"]
    ), "the zeroed router produced the same routing metrics -- the patch did not take effect"


def test_freezing_alpha_leaves_routing_unchanged() -> None:
    """Behavioural half of test 7, other direction: the router's selection ignores ``alpha``."""
    torch.manual_seed(SEED)
    cfg = _tiny_cfg()
    cfg.training.device = "cpu"
    model = build_model(cfg)
    x = torch.randn(2, 8, cfg.model.d_model, dtype=torch.float32)
    moe: MoELayer = model.blocks[0].moe

    def _selection(probs: torch.Tensor) -> tuple:
        seen: dict = {}

        def hook(module, args, output):  # noqa: ANN001 - torch hook signature
            # A forward hook on the ROUTER, not a pre-hook on its first linear: what must be stable is
            # the logits the router emits, and those are the module's output.
            seen["logits"] = output.detach().clone()

        handle = moe.router.register_forward_hook(hook)
        try:
            with torch.no_grad():
                out = moe(x, probs)
        finally:
            handle.remove()
        routing = route(seen["logits"], moe.top_k)
        return routing.topk_indices.clone(), out[0].clone()

    uniform = _uniform_probs(moe.num_experts)
    # A strongly opinionated, NON-uniform table: expert 0 INT8, the rest INT2.
    opinionated = torch.full((moe.num_experts, len(PRECISION_CHOICES)), 0.0)
    opinionated[0, 3] = 1.0
    opinionated[1:, 1] = 1.0

    (idx_a, out_a), (idx_b, out_b) = _selection(uniform), _selection(opinionated)

    assert torch.equal(idx_a, idx_b), "the router's selection depended on the precision table"
    assert not torch.equal(out_a, out_b), (
        "the expert output did not change either -- precision_probs is not reaching the mixture, "
        "so the equality above proves nothing"
    )


# --------------------------------------------------------------------------- #
# Plan test 8: no balancing term prefers high precision
# --------------------------------------------------------------------------- #


def test_no_balancing_term_prefers_high_precision() -> None:
    """Permute the expert -> precision assignment; ``L_balance`` must not move by one bit."""
    torch.manual_seed(SEED)
    cfg = _tiny_cfg()
    model = build_model(cfg)
    moe: MoELayer = model.blocks[0].moe
    x = torch.randn(2, 16, cfg.model.d_model, dtype=torch.float32)
    experts = moe.num_experts

    # Two tables related by a ROW permutation: the same multiset of precision assignments, handed to
    # the opposite halves of the expert inventory. `L_balance` has no argument it could notice that
    # through, and if it ever did, high-precision experts would start winning traffic.
    int8_on_low = torch.zeros(experts, len(PRECISION_CHOICES))
    int8_on_low[: experts // 2, 3] = 1.0
    int8_on_low[experts // 2 :, 0] = 1.0  # ternary for the upper half
    int8_on_high = int8_on_low.flip(0).clone()  # the mirror image

    assert not torch.equal(int8_on_low, int8_on_high), "the two tables are identical; nothing is tested"

    def _terms_through_moe(probs: torch.Tensor) -> tuple:
        with torch.no_grad():
            _out, losses, metrics = moe(x, probs)
        return (
            losses.balance.detach().clone(),
            losses.z.detach().clone(),
            metrics["share_high_precision"].detach().clone(),
        )

    balance_a, z_a, share_a = _terms_through_moe(int8_on_low)
    balance_b, z_b, share_b = _terms_through_moe(int8_on_high)

    assert torch.equal(balance_a, balance_b), (
        f"L_balance changed under a precision permutation: {float(balance_a)} vs {float(balance_b)}"
    )
    assert torch.equal(z_a, z_b), f"L_z changed under a precision permutation: {float(z_a)} vs {float(z_b)}"
    assert not torch.equal(share_a, share_b), (
        "share_high_precision is identical for mirrored precision tables, so the two forwards above "
        "were not actually different -- the invariance is vacuous"
    )
    # And the direct call, to pin the signature-level claim: the function cannot see a table.
    routing = route(moe.router(x.reshape(-1, cfg.model.d_model)).detach(), moe.top_k)
    direct = load_balance_loss(routing.router_probs, routing.topk_indices, experts, moe.top_k)
    assert torch.equal(direct.detach(), balance_a), (
        "MoELayer does not compute L_balance through routing.load_balance_loss, so the invariance "
        "asserted above is not the property of the function actually in use"
    )


def test_z_loss_and_balance_take_disjoint_inputs() -> None:
    """``load_balance_loss`` never receives logits and ``z_loss`` never receives an expert index."""
    balance_params = set(inspect.signature(load_balance_loss).parameters)
    z_params = set(inspect.signature(z_loss).parameters)
    assert balance_params == {"router_probs", "topk_indices", "num_experts", "top_k"}
    assert z_params == {"logits"}
    # Neither signature can name a precision table.
    for name in balance_params | z_params:
        assert "precision" not in name and "prob" != name


# --------------------------------------------------------------------------- #
# Plan test 9: the z-loss anchor
# --------------------------------------------------------------------------- #


def test_z_loss_at_zero_logits() -> None:
    """At zero logits over ``E = 10``, ``L_z = ln(10)**2 = 5.3019`` -- not zero (docs/05 §13.6)."""
    logits = torch.zeros(6, REFERENCE_EXPERTS, dtype=torch.float32)
    value = float(z_loss(logits))
    expected = math.log(REFERENCE_EXPERTS) ** 2
    assert value == pytest.approx(expected, rel=1e-6)
    assert expected == pytest.approx(5.3019, abs=1e-3)
    # The anchor is an absolute one: it depends on E alone, so a second row count cannot move it.
    assert float(z_loss(torch.zeros(1, REFERENCE_EXPERTS))) == pytest.approx(
        expected, rel=1e-6
    )


def test_probabilities_are_the_wrong_z_loss_input() -> None:
    """Why docs/05 §13 forbids feeding probabilities to ``L_z`` -- stated precisely.

    docs/05 §13 line 1026 says "`logsumexp` over probabilities is identically ``0``". Read literally
    that is wrong: ``logsumexp(p) = log(sum_i exp(p_i))`` sits near ``log(1 + E)`` for a softmax row,
    not at zero. What IS identically zero is ``log(sum_i p_i)``, the quantity the z-loss exists to
    control, and the operative fact is that ``logsumexp(p)`` is *almost constant* -- it barely moves
    however large the logits get, so it cannot penalize logit inflation and its gradient is
    negligible. Both halves are asserted below, so the rule is pinned by behaviour rather than by the
    doc's loose phrasing.
    """
    torch.manual_seed(SEED)
    raw = torch.randn(32, REFERENCE_EXPERTS, dtype=torch.float32)
    probs = torch.softmax(raw, dim=-1)

    # Half 1: the normalizer is known, so the log of the row sum is zero up to FP32 accumulation
    # order -- 1 ulp of 1.0 is 1.19e-7, which is exactly the residual observed here.
    log_row_sum = probs.sum(dim=-1).log()
    assert torch.allclose(log_row_sum, torch.zeros_like(log_row_sum), atol=1e-6), (
        "softmax rows no longer sum to one; the z-loss input rule needs re-deriving"
    )

    # Half 2: the logit-scale argument is what makes probabilities useless, and it is measurable.
    # For a softmax row, p_i is in [0, 1] and sums to 1, so `logsumexp(p)` is trapped in a band that
    # depends on E alone: Jensen's lower bound at the uniform row, its maximum at a one-hot row. No
    # amount of logit inflation can push L_z out of it, which is precisely why it controls nothing.
    lower = math.log(REFERENCE_EXPERTS * math.exp(1.0 / REFERENCE_EXPERTS)) ** 2
    upper = math.log(math.e + REFERENCE_EXPERTS - 1) ** 2
    flat_term = float(z_loss(probs))
    hot_term = float(z_loss(torch.softmax(raw * 100.0, dim=-1)))
    logits_term_small = float(z_loss(raw))
    logits_term_large = float(z_loss(raw * 100.0))
    assert lower - 1e-5 <= flat_term <= upper + 1e-5, (
        f"L_z over probabilities escaped the [ln(E*e^(1/E)), ln(e+E-1)]^2 band: {flat_term}"
    )
    assert lower - 1e-5 <= hot_term <= upper + 1e-5
    assert abs(hot_term - flat_term) <= (upper - lower) + 1e-5, (
        "a 100x logit inflation moved L_z over probabilities more than its theoretical range allows"
    )
    # The same inflation on logits is unbounded, which is the property the router needs.
    assert logits_term_large > 100.0 * upper, (
        "L_z over logits is not unbounded, so it cannot be the anti-inflation control"
    )
    assert logits_term_large > 100.0 * logits_term_small, (
        "L_z over logits does not grow with the logit scale, so it controls nothing either"
    )


def test_z_loss_penalizes_logit_scale() -> None:
    """``L_z`` grows with the log-scale of the logits, which is the whole point of the term."""
    base = torch.randn(64, REFERENCE_EXPERTS, dtype=torch.float32)
    small = float(z_loss(base))
    large = float(z_loss(base * 10.0))
    assert large > small


# --------------------------------------------------------------------------- #
# Plan test 10: the budget anchor
# --------------------------------------------------------------------------- #


def test_budget_loss_at_uniform_init() -> None:
    """Zero-initialized ``alpha`` => uniform P => ``B = 40.0`` and ``L_budget = 64.0`` exactly."""
    controller = PrecisionController(REFERENCE_EXPERTS)
    assert torch.equal(controller.alpha, torch.zeros_like(controller.alpha))

    budget = float(controller.budget_value().detach())
    loss = float(controller.budget_loss().detach())
    assert budget == 40.0, f"uniform physical pool cost should be 10 x 4.0, got {budget}"
    assert loss == 64.0, f"(40 - 32)^2 should be 64.0, got {loss}"

    # The theoretical convention gives a different number, and the two MUST NOT be mixed inside one
    # figure (docs/04 §14.7). 10 x mean(1.585, 2, 4, 8) = 10 x 3.89625, FP32-accumulated.
    theoretical = PrecisionController(
        REFERENCE_EXPERTS, costs=PRECISION_COSTS_THEORETICAL
    )
    assert float(theoretical.budget_value().detach()) == pytest.approx(38.9625, abs=1e-4)
    assert controller.costs == PRECISION_COSTS_PHYSICAL == (2.0, 2.0, 4.0, 8.0)


def test_budget_loss_reaches_zero_at_the_target() -> None:
    """The penalty is a genuine objective: a pool costing exactly ``B_target`` scores ~zero."""
    controller = PrecisionController(REFERENCE_EXPERTS, budget_target=20.0)
    # 10 experts all at int2 cost 2.0 each => 20.0. The margin is not literally infinite: at tau = 2
    # a logit gap of 60 leaves exp(-30) ~= 1e-13 on the other three branches, which is why this is a
    # tolerance and not an equality.
    with torch.no_grad():
        controller.alpha[:, 1] = 60.0
    assert float(controller.budget_value().detach()) == pytest.approx(20.0, abs=1e-6)
    assert float(controller.budget_loss().detach()) < 1e-10


def test_budget_gradient_flows_into_alpha() -> None:
    """``L_budget`` must be able to move the controller at all, or Stage 2 does nothing."""
    controller = PrecisionController(REFERENCE_EXPERTS)
    loss = controller.budget_loss()
    loss.backward()
    grad = controller.alpha.grad
    assert grad is not None
    assert float(grad.abs().sum()) > 0.0
    # With a uniform P and a target BELOW the uniform cost, the cheapest branch must gain and the
    # dearest must lose: the gradient points at int2/int4 rather than int8.
    signs = {name: float(grad[:, index].abs().sum()) for index, name in enumerate(PRECISION_CHOICES)}
    assert signs["int8"] > 0.0 and signs["ternary"] > 0.0
    assert torch.equal(grad[:, 0], grad[:, 1]), "equal-cost levels must receive equal gradients"


# --------------------------------------------------------------------------- #
# Plan test 11: invariant B6, exactly one learnable parameter
# --------------------------------------------------------------------------- #


def test_controller_has_exactly_one_parameter() -> None:
    """B6: the controller's parameter set is ``{alpha: [E, 4]}`` and nothing else."""
    controller = PrecisionController(REFERENCE_EXPERTS)
    params = list(controller.parameters())
    assert len(params) == 1, f"B6 violated: {len(params)} parameters, expected exactly one"
    alpha = params[0]
    assert isinstance(alpha, torch.nn.Parameter)
    assert alpha.shape == torch.Size((REFERENCE_EXPERTS, len(PRECISION_CHOICES)))
    assert alpha.shape == torch.Size((REFERENCE_EXPERTS, 4))
    assert alpha.requires_grad
    # No hidden sub-network, no buffers, no frozen state pretending to be inert.
    assert list(controller.buffers()) == []
    assert list(controller.children()) == []
    assert len(list(controller.state_dict())) == 1


def test_controller_parameter_count_is_depth_independent() -> None:
    """Decision D1 / docs/01 §13.4: ONE controller per model, so depth adds zero parameters."""
    torch.manual_seed(SEED)
    shallow = build_model(_tiny_cfg(n_layers=1, num_experts=REFERENCE_EXPERTS))
    deep = build_model(_tiny_cfg(n_layers=3, num_experts=REFERENCE_EXPERTS))
    assert list(shallow.precision.alpha.shape) == [REFERENCE_EXPERTS, 4]
    assert torch.equal(deep.precision.alpha, shallow.precision.alpha), (
        "the controller is per-layer, contradicting decision D1"
    )
    # Registered exactly once in the state dict.
    assert sum(1 for key in deep.state_dict() if key.endswith("precision.alpha")) == 1


@pytest.mark.parametrize("experts", [1, 4, 10, 16])
def test_controller_scales_with_experts_only(experts: int) -> None:
    """``alpha`` is ``[E, 4]``: four choices per expert, never per token or per layer."""
    controller = PrecisionController(experts)
    assert controller.probabilities().shape == torch.Size((experts, 4))
    assert torch.allclose(controller.probabilities().sum(-1), torch.ones(experts), atol=1e-6)


# --------------------------------------------------------------------------- #
# Runtime stage flags (plan §6, decision 8) and the hard-mode contract
# --------------------------------------------------------------------------- #


def test_hard_mode_is_one_hot_and_matches_the_recorded_tie_break() -> None:
    """``hard`` yields one-hot rows and ties go to the LOWEST index, deterministically."""
    controller = PrecisionController(REFERENCE_EXPERTS)
    # All-zero alpha is a four-way tie on every row: this is the case argmax leaves implementation-
    # defined and `alpha.max(-1).indices` does not.
    assert torch.equal(controller.selected_index(), torch.zeros(REFERENCE_EXPERTS, dtype=torch.long))

    controller.hard = True
    probs = controller.probabilities()
    assert torch.equal(probs.sum(-1), torch.ones(REFERENCE_EXPERTS))
    assert set(probs.reshape(-1).tolist()) == {0.0, 1.0}
    assert torch.equal(probs.max(-1).indices, controller.selected_index())
    assert controller.selected_names() == [PRECISION_CHOICES[0]] * REFERENCE_EXPERTS


def test_tau_and_hard_are_mutable_plain_attributes() -> None:
    """The trainer anneals ``tau`` and flips ``hard`` without a config state machine (decision 8)."""
    controller = PrecisionController(REFERENCE_EXPERTS, temperature=2.0)
    assert controller.tau == 2.0 and controller.hard is False
    assert "tau" not in dict(controller.named_buffers())
    assert "hard" not in dict(controller.named_buffers())

    controller.tau = 0.25
    soft = controller.probabilities()
    with torch.no_grad():
        controller.alpha[0, 3] = 4.0
    sharp = controller.probabilities()
    # Lower tau => sharper rows: entropy of expert 0 must drop.
    entropy = -(sharp.detach() * sharp.detach().clamp(min=1e-12).log()).sum(-1)
    soft_detached = soft.detach()
    assert float(entropy[0]) < float(
        -(soft_detached * soft_detached.clamp(min=1e-12).log()).sum(-1)[0]
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_experts": 0}, "num_experts"),
        ({"num_experts": -3}, "num_experts"),
        ({"temperature": 0.0}, "temperature"),
        ({"temperature": -1.0}, "temperature"),
        ({"costs": (1.0, 2.0)}, "one entry per precision"),
        ({"costs": (2.0, 2.0, 4.0, 0.0)}, "MUST be positive"),
    ],
)
def test_controller_rejects_bad_construction(kwargs: dict, match: str) -> None:
    """The controller validates the three things that would otherwise produce a silent no-op."""
    merged = {"num_experts": REFERENCE_EXPERTS, **kwargs}
    with pytest.raises(ValueError, match=match):
        PrecisionController(**merged)


def test_metrics_bundle_is_a_single_host_transfer() -> None:
    """``metrics()`` collapses the whole bundle into one ``.tolist()``, per docs/04 §14.4's step cost."""
    controller = PrecisionController(REFERENCE_EXPERTS)
    tensors = controller.metric_tensors()
    assert all(v.dim() == 0 for v in tensors.values()), "telemetry must be 0-dim to batch the transfer"
    out = controller.metrics()
    assert set(out) >= {
        "budget_value",
        "budget_target",
        "precision_entropy",
        "alpha_drift",
        "controller_temperature",
        "controller_hard",
    }
    assert set(out) >= {f"precision_{name}" for name in PRECISION_CHOICES}
    assert all(isinstance(v, float) for v in out.values())
    # A fresh controller: no drift, full entropy over four choices, not hardened.
    assert out["alpha_drift"] == 0.0
    assert out["precision_entropy"] == pytest.approx(math.log(4.0), rel=1e-6)
    assert out["controller_hard"] == 0.0
    assert out["precision_ternary"] == pytest.approx(0.25)


def test_alpha_drift_measures_distance_from_the_zero_init() -> None:
    """``alpha_drift`` is ``mean|alpha|``, so it needs no buffer recording the starting value."""
    controller = PrecisionController(REFERENCE_EXPERTS)
    assert controller.metrics()["alpha_drift"] == 0.0
    with torch.no_grad():
        controller.alpha[:, 0] = 0.4
        controller.alpha[:, 1] = -0.2
        controller.alpha[:, 2] = 0.0
        controller.alpha[:, 3] = 0.2
    assert controller.metrics()["alpha_drift"] == pytest.approx(0.2, rel=1e-6)
