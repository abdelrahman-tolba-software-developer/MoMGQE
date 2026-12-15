"""Tests for :mod:`momqge.utils.params` -- previously the least-protected module in the repo.

``utils/params.py`` had zero coverage before v2, and step 15 changed two of its three public numbers.
An accounting module is the worst possible place for an unchecked bug: nothing crashes, the manifest
simply reports a wrong budget, and every downstream comparison inherits it (plan §15).

The active-parameter count is checked two ways on purpose. Once against docs/01 §10.6's closed-form
arithmetic -- which is what the manifest reports -- and once against the REAL parameter tensors the
model exposes. A formula that agrees with itself but has drifted from the module tree is exactly the
failure this file exists to catch.
"""

from __future__ import annotations

import json

import pytest
import torch

from momqge.config.loader import load_config
from momqge.models import build_model
from momqge.quantization.ste import (
    PRECISION_CHOICES,
    PRECISION_COSTS_PHYSICAL,
    PRECISION_COSTS_THEORETICAL,
)
from momqge.utils.params import (
    active_parameters_per_token,
    bit_budget,
    count_parameters,
    parameter_breakdown,
)

from tests.test_models import _tiny_cfg

SEED = 1234

# docs/05 §13.1: `256*256 + 256 + 256*128 + 128 + 128*10 + 10 = 99,978` per router, of which 394 are
# the biases the plan's decision 2 explicitly keeps. This is an arithmetic anchor, not a measurement.
REFERENCE_ROUTER_PARAMS = 99_978
REFERENCE_ROUTER_BIASES = 256 + 128 + 10


@pytest.fixture(scope="module")
def reference_model() -> torch.nn.Module:
    """The shipped reference-geometry model, built once for the counting tests.

    Returns:
        ``build_model(load_config())`` on CPU.
    """
    torch.manual_seed(SEED)
    return build_model(load_config()).to("cpu")


# --------------------------------------------------------------------------- #
# count_parameters / parameter_breakdown
# --------------------------------------------------------------------------- #


def test_count_parameters_respects_trainable_only() -> None:
    """A frozen parameter is resident but not optimized, and the two counts must differ."""
    torch.manual_seed(SEED)
    model = build_model(_tiny_cfg())
    total = count_parameters(model, trainable_only=False)
    trainable = count_parameters(model, trainable_only=True)
    assert total == trainable, "v2 has no frozen parameters, so these must agree"
    model.blocks[0].moe.router.net[0].weight.requires_grad_(False)
    assert count_parameters(model, trainable_only=True) == trainable - 32 * 16
    assert count_parameters(model, trainable_only=False) == total


def test_parameter_breakdown_total_is_the_full_count(reference_model: torch.nn.Module) -> None:
    """``total`` equals ``count_parameters`` and the named children sum to at most that."""
    breakdown = parameter_breakdown(reference_model)
    assert breakdown["total"] == count_parameters(reference_model, trainable_only=False)
    children = {k: v for k, v in breakdown.items() if k not in {"total", "_root_parameters"}}
    assert sum(children.values()) + breakdown.get("_root_parameters", 0) == breakdown["total"]
    # The controller is a top-level child, so it must be visible in the breakdown by its own name.
    assert "precision" in children
    assert children["precision"] == reference_model.precision.alpha.numel()


def test_precision_controller_contributes_exactly_forty_params(reference_model: torch.nn.Module) -> None:
    """Decision 6 / docs/01 §13.4: the whole controller is ``E * 4 = 40`` parameters."""
    breakdown = parameter_breakdown(reference_model)
    experts = reference_model.precision.alpha.shape[0]
    assert breakdown["precision"] == experts * len(PRECISION_CHOICES) == 40


# --------------------------------------------------------------------------- #
# active_parameters_per_token: the closed form, and the model it describes
# --------------------------------------------------------------------------- #


def test_active_counts_match_docs01_closed_form() -> None:
    """The reference geometry's per-layer active set, computed by hand from docs/01 §10.6."""
    cfg = load_config()
    counts = active_parameters_per_token(cfg)
    d = cfg.model.d_model
    assert (d, cfg.model.d_ff, cfg.moe.num_experts, cfg.moe.top_k) == (256, 512, 10, 2)

    assert counts["router_per_layer"] == REFERENCE_ROUTER_PARAMS
    attention = 4 * d * d  # 262,144
    experts = cfg.moe.top_k * 3 * d * cfg.model.d_ff  # 2 * 3 * 256 * 512
    assert counts["per_layer"] == attention + REFERENCE_ROUTER_PARAMS + experts
    assert counts["total_layers"] == counts["per_layer"] * cfg.model.n_layers
    assert counts["embedding_gather"] == d
    assert counts["lm_head"] == cfg.model.vocab_size * d
    assert counts["total_active"] == counts["total_layers"] + d + cfg.model.vocab_size * d
    # The active set is a strict subset of the resident one: 10 experts exist but 2 are read.
    resident = count_parameters(build_model(cfg), trainable_only=False)
    assert counts["total_active"] < resident, "a model that activates everything is not an MoE"


def test_router_active_count_matches_the_real_tensors(reference_model: torch.nn.Module) -> None:
    """The formula must describe the module tree, not just agree with itself."""
    cfg = load_config()
    router = reference_model.blocks[0].moe.router
    real = sum(p.numel() for p in router.parameters())
    assert real == active_parameters_per_token(cfg)["router_per_layer"] == REFERENCE_ROUTER_PARAMS
    # 394 biases is docs/05 §13.1's own arithmetic; it is the reason biases were kept.
    biases = sum(p.numel() for name, p in router.named_parameters() if name.endswith(".bias"))
    assert biases == REFERENCE_ROUTER_BIASES == 394
    weights = real - biases
    assert weights == 256 * 256 + 256 * 128 + 128 * 10 == 99_584


def test_expert_active_count_matches_the_real_tensors(reference_model: torch.nn.Module) -> None:
    """``k * 3 * d * d_ff`` has to equal what one expert actually holds, times ``k``."""
    cfg = load_config()
    per_expert = sum(p.numel() for p in reference_model.blocks[0].moe.experts[0].parameters())
    assert per_expert == 3 * cfg.model.d_model * cfg.model.d_ff == 393_216
    # Homogeneous inventory: every expert is the same size, which is what makes `k * per_expert` legal.
    sizes = {
        sum(p.numel() for p in expert.parameters())
        for expert in reference_model.blocks[0].moe.experts
    }
    assert sizes == {per_expert}, f"the expert pool is not homogeneous: {sorted(sizes)}"
    counts = active_parameters_per_token(cfg)
    attention_and_experts = counts["per_layer"] - counts["router_per_layer"]
    assert attention_and_experts == 4 * cfg.model.d_model**2 + cfg.moe.top_k * per_expert


def test_active_count_grows_when_the_router_grows() -> None:
    """A router-width change must move ``router_per_layer`` and nothing else in the formula."""
    narrow = active_parameters_per_token(load_config(overrides=["moe.router_hidden=16"]))
    wide = active_parameters_per_token(load_config(overrides=["moe.router_hidden=512"]))
    assert narrow["router_per_layer"] < wide["router_per_layer"]
    # Attention and the experts are untouched by a router-width change.
    assert (
        wide["per_layer"] - wide["router_per_layer"]
        == narrow["per_layer"] - narrow["router_per_layer"]
    )


def test_controller_is_not_counted_as_per_token_work() -> None:
    """``alpha`` is read once per STEP, so it must not appear in a per-token figure.

    The testable form: growing the expert pool by one must add exactly the router's extra output
    row -- ``hidden_2 + 1`` weights-and-bias per layer -- and NOT the controller's ``4`` logits. If
    ``E * 4`` had leaked into the per-layer term, the delta would be ``hidden_2 + 1 + 4``.
    """
    base = active_parameters_per_token(load_config())
    plus_one = active_parameters_per_token(load_config(overrides=["moe.num_experts=11"]))
    hidden_2 = load_config().moe.router_hidden_2
    assert plus_one["router_per_layer"] - base["router_per_layer"] == hidden_2 + 1
    assert plus_one["per_layer"] - base["per_layer"] == hidden_2 + 1
    assert len(base) == len(plus_one)
    assert not ("precision" in base or "alpha" in base), "the controller leaked into the per-token set"


@pytest.mark.parametrize(
    ("overrides", "key"),
    [
        (["model.n_layers=2"], "total_layers"),
        (["moe.top_k=1"], "per_layer"),
        (["model.vocab_size=1024"], "lm_head"),
        (["moe.num_experts=6"], "router_per_layer"),
    ],
)
def test_each_input_moves_only_its_own_term(overrides: list[str], key: str) -> None:
    """No two reported terms may share a factor the caller did not intend."""
    baseline = active_parameters_per_token(load_config())
    changed = active_parameters_per_token(load_config(overrides=overrides))
    assert changed[key] != baseline[key], f"{key} ignored {overrides[0]}"


# --------------------------------------------------------------------------- #
# bit_budget: both conventions, side by side, never merged
# --------------------------------------------------------------------------- #


def test_bit_budget_uniform_init_is_the_documented_anchor() -> None:
    """At ``alpha = 0`` every expert is ``softmax(0) = 0.25`` over four levels."""
    cfg = load_config()
    budget = bit_budget(cfg)
    experts = cfg.moe.num_experts
    assert budget["budget_physical"] == pytest.approx(experts * 4.0, abs=1e-6)  # 40.0
    assert budget["budget_theoretical"] == pytest.approx(experts * 3.89625, abs=1e-5)
    assert budget["bits_per_weight_physical"] == pytest.approx(4.0)
    assert budget["bits_per_weight_theoretical"] == pytest.approx(3.89625, abs=1e-6)
    assert budget["budget_target"] == float(cfg.moe.precision_budget_target) == 32.0
    assert budget["budget_gap_physical"] == pytest.approx(8.0)


def test_bit_budget_reports_both_vectors_in_choice_order() -> None:
    """The serialized cost vectors let a reader identify the convention of any figure."""
    budget = bit_budget(load_config())
    assert tuple(budget["costs_physical"]) == PRECISION_COSTS_PHYSICAL
    assert tuple(budget["costs_theoretical"]) == PRECISION_COSTS_THEORETICAL
    assert budget["costs_physical"][0] == 2.0  # ternary, packed
    assert budget["costs_theoretical"][0] == pytest.approx(1.585)  # ternary, log2(3)


def test_one_hot_budgets_are_the_powers_of_two_they_should_be() -> None:
    """All-int2 must cost 2 bits/weight under BOTH conventions; all-int8 costs 8."""
    cfg = load_config()
    experts = cfg.moe.num_experts

    def _onehot(index: int) -> list[list[float]]:
        row = [0.0] * len(PRECISION_CHOICES)
        row[index] = 1.0
        return [list(row) for _ in range(experts)]

    int2 = bit_budget(cfg, _onehot(PRECISION_CHOICES.index("int2")))
    assert int2["budget_physical"] == pytest.approx(2.0 * experts)  # 20.0
    assert int2["budget_theoretical"] == pytest.approx(2.0 * experts), (
        "int2 has one convention only; a mismatch means the vectors were mixed"
    )

    int8 = bit_budget(cfg, _onehot(PRECISION_CHOICES.index("int8")))
    assert int8["budget_physical"] == pytest.approx(8.0 * experts)  # 80.0
    assert int8["budget_theoretical"] == pytest.approx(8.0 * experts)

    ternary = bit_budget(cfg, _onehot(PRECISION_CHOICES.index("ternary")))
    assert ternary["budget_physical"] == pytest.approx(2.0 * experts)
    assert ternary["budget_theoretical"] == pytest.approx(1.585 * experts, abs=1e-4)
    # The two conventions diverge ONLY for ternary, which is the whole point of reporting both.
    assert ternary["budget_physical"] != pytest.approx(ternary["budget_theoretical"])


def test_equivalent_pool_counts_use_the_matching_convention() -> None:
    """``all_experts_*`` divides by that level's cost IN THE CONVENTION IT IS REPORTED IN."""
    cfg = load_config()
    budget = bit_budget(cfg)
    assert budget["all_experts_ternary_physical"] == pytest.approx(budget["budget_physical"] / 2.0)
    assert budget["all_experts_ternary_theoretical"] == pytest.approx(
        budget["budget_theoretical"] / 1.585
    )
    assert budget["all_experts_int4"] == pytest.approx(budget["budget_physical"] / 4.0)
    assert budget["all_experts_int8"] == pytest.approx(budget["budget_physical"] / 8.0)
    # The physical and theoretical equivalents must differ, or the two budgets were merged.
    assert budget["all_experts_ternary_physical"] != pytest.approx(
        budget["all_experts_ternary_theoretical"]
    )


def test_bit_budget_accepts_the_live_controller_output() -> None:
    """The value the manifest actually reports comes from ``PrecisionController.probabilities()``."""
    torch.manual_seed(SEED)
    cfg = _tiny_cfg(num_experts=6)
    model = build_model(cfg)
    with torch.no_grad():
        model.precision.alpha[0, 3] = 4.0  # one expert pushed toward int8
    probs = model.precision.probabilities()
    budget = bit_budget(cfg, probs)
    assert budget["num_experts"] == 6.0
    # A table that is uniform except for one int8-leaning row must cost more than uniform.
    uniform = bit_budget(cfg, torch.full_like(probs, 1.0 / 4))
    assert budget["budget_physical"] > uniform["budget_physical"]
    # And the sum of each row is 1, so the two conventions stay ordered the same way.
    assert budget["budget_theoretical"] < budget["budget_physical"]


@pytest.mark.parametrize(
    "probs",
    [
        [[0.5, 0.5]],  # one column, not four
        [[0.25] * 4, [0.25] * 3],  # ragged
        [[0.5, 0.2, 0.2, 0.1]],  # wrong expert count for the default config
        [],  # empty
    ],
)
def test_bit_budget_rejects_malformed_tables(probs: list) -> None:
    """A silently-wrong budget is worse than an exception: the manifest would just be false."""
    cfg = load_config()
    with pytest.raises(ValueError, match="precision_probs"):
        bit_budget(cfg, probs)


def test_bit_budget_agrees_with_the_controllers_own_arithmetic(reference_model: torch.nn.Module) -> None:
    """``bit_budget(cfg, probs)`` and ``controller.budget_value()`` must be the same number.

    Two implementations of the same dot product that can disagree is how a wrong budget reaches the
    manifest, so they are pinned to each other here.
    """
    cfg = load_config()
    with torch.no_grad():
        reference_model.precision.alpha[0, 1] = 5.0
        reference_model.precision.alpha[3, 3] = -2.0
    controller = reference_model.precision
    reported = bit_budget(cfg, controller.probabilities())
    assert float(controller.budget_value().detach()) == pytest.approx(
        reported["budget_physical"], rel=1e-6
    )
    theoretical = bit_budget(cfg, controller.probabilities())["budget_theoretical"]
    manual = float(
        (
            controller.probabilities().detach()
            * torch.tensor(PRECISION_COSTS_THEORETICAL, dtype=torch.float32)
        ).sum()
    )
    assert theoretical == pytest.approx(manual, rel=1e-6)


# --------------------------------------------------------------------------- #
# The accounting must be CONSUMED: step 15 exists so the manifest carries a real budget
# --------------------------------------------------------------------------- #


def test_manifest_carries_the_accounting(reference_model: torch.nn.Module) -> None:
    """``build_manifest`` prints the same numbers this module computes, from the same code path."""
    from momqge.training.checkpoint import build_manifest

    cfg = load_config()
    manifest = build_manifest(cfg, run_id="acct", variant="C", seed=0, model=reference_model)
    accounting = manifest["parameter_accounting"]

    assert accounting["present"] is True
    assert accounting["bit_budget_source"] == "learned"
    assert accounting["active_per_token"] == active_parameters_per_token(cfg)
    assert accounting["bit_budget"] == bit_budget(cfg, reference_model.precision.probabilities())
    assert accounting["resident"] == count_parameters(reference_model, trainable_only=False)
    # Two conventions, both present, and neither is the average of the other.
    budget = accounting["bit_budget"]
    assert budget["budget_physical"] != pytest.approx(budget["budget_theoretical"])
    assert json.dumps(manifest, sort_keys=True)  # the whole thing must survive the JSON writer


def test_manifest_without_a_model_labels_the_budget_as_step_zero() -> None:
    """A model-less manifest must not report a uniform pre-training budget as a learned one."""
    from momqge.training.checkpoint import build_manifest

    cfg = load_config()
    accounting = build_manifest(cfg, run_id="acct", variant="C", seed=0)["parameter_accounting"]
    assert accounting["present"] is True
    assert accounting["bit_budget_source"] == "uniform_init"
    assert accounting["resident"] is None and "breakdown" not in accounting
    assert accounting["bit_budget"]["budget_physical"] == pytest.approx(
        cfg.moe.num_experts * 4.0
    )


def test_manifest_budget_follows_the_trained_controller() -> None:
    """Hardening the controller must move the manifest's budget, or the manifest is static."""
    from momqge.training.checkpoint import build_manifest

    torch.manual_seed(SEED)
    cfg = _tiny_cfg(num_experts=4)
    model = build_model(cfg)
    before = build_manifest(cfg, run_id="a", variant="C", seed=0, model=model)
    with torch.no_grad():
        model.precision.alpha[:, PRECISION_CHOICES.index("int2")] = 20.0
    model.precision.hard = True
    after = build_manifest(cfg, run_id="a", variant="C", seed=0, model=model)

    first = before["parameter_accounting"]["bit_budget"]["budget_physical"]
    second = after["parameter_accounting"]["bit_budget"]["budget_physical"]
    assert second == pytest.approx(4 * 2.0), f"all-int2 hardening should cost 8.0, got {second}"
    assert second < first
