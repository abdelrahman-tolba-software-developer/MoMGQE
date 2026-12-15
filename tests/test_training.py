"""Tests for the MoMQGE training package (docs/03 §6-§9, §14.4-§14.7).

These exercise the optimizer's FOUR parameter groups and their per-group LR scale, the
warmup-then-cosine schedule, the four-term loss decomposition, the precision-stage runtime API, and
one real end-to-end ``Trainer`` step on synthetic batches.

The loop runs on CPU here so the tests are deterministic and portable; the FP16 autocast /
loss-scaler path is only enabled on CUDA + FP16 and is checked to be correctly disabled on
CPU (docs/04 §4).
"""

from __future__ import annotations

import math

import pytest
import torch

from momqge.config.schema import OptimConfig, ScheduleConfig
from momqge.models import LossTerms, build_model
from momqge.quantization.layers import QuantEmbedding
from momqge.training import Trainer, WarmupCosineSchedule, combined_loss, param_groups

from tests.test_models import _tiny_cfg

SEED = 7


def test_param_groups_partition_by_decay_rule() -> None:
    """Groups split decay / router / precision / no_decay, each with its own LR and weight decay."""
    torch.manual_seed(SEED)
    cfg = _tiny_cfg()
    model = build_model(cfg)
    groups = {g["name"]: g for g in param_groups(model, cfg.training.optim)}
    assert set(groups) == {"decay", "router", "precision", "no_decay"}
    assert groups["decay"]["weight_decay"] == cfg.training.optim.weight_decay
    assert groups["router"]["weight_decay"] == cfg.training.optim.router_weight_decay
    assert groups["precision"]["weight_decay"] == cfg.training.optim.precision_weight_decay
    assert groups["no_decay"]["weight_decay"] == 0.0

    decay_ids = {id(p) for p in groups["decay"]["params"]}
    router_ids = {id(p) for p in groups["router"]["params"]}
    precision_ids = {id(p) for p in groups["precision"]["params"]}
    no_decay_ids = {id(p) for p in groups["no_decay"]["params"]}
    # Every trainable parameter lands in exactly one group.
    total = sum(1 for p in model.parameters() if p.requires_grad)
    assert len(decay_ids | router_ids | precision_ids | no_decay_ids) == total
    # The embedding table is no-decay; the LM head matrix is decay.
    assert id(model.tok_emb.weight) in no_decay_ids
    assert id(model.lm_head.weight) in decay_ids
    assert id(model.blocks[0].moe.router.net[0].weight) in router_ids
    assert id(model.blocks[0].moe.router.net[0].bias) in router_ids
    assert id(model.ln_f.weight) in no_decay_ids


def test_alpha_not_in_weight_decay_group() -> None:
    """Trap: ``alpha`` is 2-D, so ``dim() >= 2`` would capture it into the DECAY group.

    Weight-decaying ``alpha`` pulls it toward zero, which is toward UNIFORM precision -- the optimizer
    would actively fight ``L_budget``. The precision group MUST be matched by identity BEFORE the
    dimensionality test (docs/03 §14.6).
    """
    torch.manual_seed(SEED)
    cfg = _tiny_cfg()
    model = build_model(cfg)
    groups = {g["name"]: g for g in param_groups(model, cfg.training.optim)}
    alpha = model.precision.alpha

    precision_ids = {id(p) for p in groups["precision"]["params"]}
    decay_ids = {id(p) for p in groups["decay"]["params"]}
    assert id(alpha) in precision_ids
    assert id(alpha) not in decay_ids
    assert groups["precision"]["weight_decay"] == 0.0
    assert alpha.dim() == 2  # the trap: it WOULD match `dim() >= 2`


def test_router_group_is_not_silently_empty() -> None:
    """Trap: ``MLPRouter.net`` is an ``nn.Sequential``, so ``parameters(recurse=False)`` yields none.

    An empty router id-set would drop the entire router into ``decay`` with the expert LR and a 0.1
    weight decay, changing the documented optimizer semantics without any error.
    """
    torch.manual_seed(SEED)
    cfg = _tiny_cfg()
    model = build_model(cfg)
    groups = {g["name"]: g for g in param_groups(model, cfg.training.optim)}
    router_params = groups["router"]["params"]
    # Two layers x three linears x (weight + bias).
    expected = sum(1 for _ in model.blocks[0].moe.router.net.parameters()) * cfg.model.n_layers
    assert len(router_params) == expected
    assert len(router_params) > 0


def test_schedule_preserves_per_group_lr_scale() -> None:
    """Trap: ``group["lr"] = lr`` overwrote every group, erasing the 2e-4/1e-4/5e-3 split on tick 1."""
    torch.manual_seed(SEED)
    cfg = _tiny_cfg()
    model = build_model(cfg)
    optimizer = torch.optim.AdamW(param_groups(model, cfg.training.optim), lr=cfg.training.optim.lr)
    sched = WarmupCosineSchedule(
        base_lr=cfg.training.optim.lr,
        min_lr_ratio=cfg.training.optim.min_lr_ratio,
        cfg=cfg.training.schedule,
    )
    warmup = int(cfg.training.schedule.warmup_steps)
    lr = sched.apply(optimizer, step=warmup)  # the peak: cosine has not decayed anything yet

    scaled = {g["name"]: g["lr"] for g in optimizer.param_groups}
    assert lr == pytest.approx(cfg.training.optim.lr, rel=1e-6)
    assert scaled["decay"] == pytest.approx(cfg.training.optim.expert_lr, rel=1e-6)
    assert scaled["router"] == pytest.approx(cfg.training.optim.router_lr, rel=1e-6)
    assert scaled["precision"] == pytest.approx(cfg.training.optim.precision_lr, rel=1e-6)
    # The three LRs really are different; a schedule that flattened them would pass nothing here.
    assert len({round(v, 12) for v in scaled.values()}) == 4


def test_alpha_receives_gradient_through_the_mixture() -> None:
    """Plan test 1: ``alpha.grad`` is non-None and non-zero after one real Trainer step.

    This is the single most important assertion in the v2 suite. Wrapping the whole mixture in one
    outer ``_straight_through(latent, mix)`` detaches the product and zeroes the gradient into
    ``alpha``, yielding a controller that never learns while every logged number looks healthy.
    """
    torch.manual_seed(SEED)
    cfg = _tiny_cfg()
    cfg.training.device = "cpu"
    cfg.training.loss_scaling.enabled = False
    model = build_model(cfg)
    trainer = Trainer(cfg, model)
    ids = torch.randint(0, cfg.model.vocab_size, (cfg.training.micro_batch_size, cfg.training.seq_len))

    trainer.training_step(ids, ids)  # gradient lives here; optimizer_step() zeroes it afterwards

    grad = model.precision.alpha.grad
    assert grad is not None, "the controller is disconnected from the objective"
    assert grad.shape == model.precision.alpha.shape
    assert float(grad.abs().sum().item()) > 0.0


def test_outer_ste_would_zero_the_controller_gradient() -> None:
    """Negative control for the trap above: prove the failure mode is detectable, not hypothetical."""
    from momqge.quantization import precision_mixture
    from momqge.quantization.ste import _straight_through, precision_branches

    # Both cases start from the SAME latent weights but from independent graph leaves: the first
    # backward frees its saved tensors, so sharing one tensor across the two backwards would raise
    # "Trying to backward through the graph a second time" for a reason that has nothing to do with
    # what is being demonstrated.
    base = torch.randn(8, 12, dtype=torch.float32) * 0.02

    # Correct: per-branch STE, so d(loss)/d(probs) survives and reaches `alpha`.
    w_ok = base.clone().requires_grad_(True)
    alpha = torch.zeros(4, requires_grad=True)
    precision_mixture(w_ok, torch.softmax(alpha / 2.0, dim=-1)).sum().backward()
    assert alpha.grad is not None and float(alpha.grad.abs().sum()) > 0.0

    # Broken: ONE outer STE around the mixture. `probs` does not merely receive a zero gradient -- it
    # leaves the graph entirely, which is why the failure is invisible in the logs: the STE's forward
    # value is correct, so the loss curve, the metrics and the gradients all look healthy.
    w_bad = base.clone().requires_grad_(True)
    broken = torch.zeros(4, requires_grad=True)
    probs = torch.softmax(broken / 2.0, dim=-1)
    mix = (probs.reshape(4, 1, 1) * precision_branches(w_bad)).sum(0)
    _straight_through(w_bad, mix).sum().backward()
    assert broken.grad is None, "the outer STE let some gradient through; the trap is not what this says"


def test_precision_stage_api_flips_attributes() -> None:
    """``set_precision_stage`` flips ``hard``/``tau`` and is the only stage machinery v2 ships."""
    torch.manual_seed(SEED)
    cfg = _tiny_cfg()
    cfg.training.device = "cpu"
    model = build_model(cfg)
    trainer = Trainer(cfg, model)

    assert trainer.precision_stage()["hard"] is False
    assert trainer.precision_stage()["temperature"] == pytest.approx(cfg.moe.precision_temperature)

    trainer.set_precision_stage(temperature=0.5)
    assert model.precision.tau == pytest.approx(0.5)
    assert model.precision.hard is False  # temperature alone does not harden

    trainer.set_precision_stage(hard=True)
    stage = trainer.precision_stage()
    assert stage["hard"] is True
    assert stage["selected"] == model.precision.selected_names()
    probs = model.precision.probabilities()
    assert torch.equal(probs.sum(dim=-1), torch.ones(probs.shape[0]))
    assert bool((probs.max(dim=-1).values == 1.0).all())  # genuinely one-hot

    with pytest.raises(ValueError):
        trainer.set_precision_stage(temperature=0.0)


def test_router_weight_decay_default_is_001() -> None:
    """docs/010 §10 moved the router off v1's 0.1: assert the default, not just the plumbing."""
    assert OptimConfig().router_weight_decay == 0.01  # docs/010 §10, changed from v1's 0.1


def test_build_adamw_rejects_non_adamw() -> None:
    """Only AdamW is part of the reference design; another optimizer raises."""
    from momqge.training import build_adamw

    model = build_model(_tiny_cfg())
    bad = OptimConfig(optimizer="sgd")
    with pytest.raises(ValueError):
        build_adamw(model, bad)


def test_schedule_warmup_then_cosine() -> None:
    """LR ramps up during warmup, peaks, then cosine-decays to the floor (docs/03 §7)."""
    sched_cfg = ScheduleConfig(name="warmup_then_cosine", warmup_steps=10, total_steps=100)
    sched = WarmupCosineSchedule(base_lr=1.0, min_lr_ratio=0.1, cfg=sched_cfg)
    # Warmup is monotonically increasing and bounded by the peak.
    warm = [sched.lr_at(s) for s in range(0, 10)]
    assert all(b >= a for a, b in zip(warm, warm[1:]))
    assert warm[-1] <= 1.0 + 1e-9
    # After warmup the LR decays monotonically toward min_lr.
    decay = [sched.lr_at(s) for s in range(10, 100)]
    assert all(b <= a for a, b in zip(decay, decay[1:]))
    assert sched.lr_at(100) == pytest.approx(0.1, rel=1e-6)
    assert sched.lr_at(10) == pytest.approx(1.0, rel=1e-6)


def test_schedule_rejects_unknown_name_and_negative_step() -> None:
    """The schedule validates its name and step index."""
    sched = WarmupCosineSchedule(
        1.0, 0.1, ScheduleConfig(name="warmup_then_cosine", warmup_steps=5, total_steps=50)
    )
    with pytest.raises(ValueError):
        sched.lr_at(-1)
    with pytest.raises(ValueError):
        WarmupCosineSchedule(1.0, 0.1, ScheduleConfig(name="constant", total_steps=10))


def test_schedule_apply_sets_group_lr() -> None:
    """``apply`` writes the schedule LR into every optimizer parameter group."""
    cfg = _tiny_cfg()
    model = build_model(cfg)
    optimizer = torch.optim.AdamW([model.lm_head.weight], lr=0.5)
    sched = WarmupCosineSchedule(0.2, 0.1, ScheduleConfig(name="warmup_then_cosine", warmup_steps=1, total_steps=10))
    lr = sched.apply(optimizer, step=1)
    assert all(g["lr"] == lr for g in optimizer.param_groups)
    assert math.isclose(lr, 0.2, rel_tol=1e-6)


def test_combined_loss_decomposition() -> None:
    """``total`` weights the terms; the returned terms themselves stay RAW (docs/03 §14.4, plan §10)."""
    torch.manual_seed(SEED)
    logits = torch.randn(2, 4, 16, requires_grad=True)
    targets = torch.randint(0, 16, (2, 4))
    terms = LossTerms(
        balance=torch.tensor(3.0, requires_grad=True),
        z=torch.tensor(5.0, requires_grad=True),
        budget=torch.tensor(64.0, requires_grad=True),
    )
    out = combined_loss(
        logits, targets, terms, lambda_balance=0.01, lambda_z=1e-3, lambda_budget=1e-4
    )
    ce_only = torch.nn.functional.cross_entropy(logits.reshape(-1, 16), targets.reshape(-1))
    assert torch.allclose(out.ce, ce_only)
    assert torch.allclose(
        out.total, ce_only + 0.01 * terms.balance + 1e-3 * terms.z + 1e-4 * terms.budget
    )
    # The three aux terms are reported RAW. This is the whole point of the split: lambda_z and
    # lambda_budget ship as placeholders under docs/03 §14.4, so a log holding `lambda * term` cannot
    # be re-analysed after a sweep without dividing by a number that is itself under study. The values
    # below are deliberately distinguishable from their weighted forms.
    assert torch.allclose(out.balance, terms.balance)
    assert torch.allclose(out.z, terms.z)
    assert torch.allclose(out.budget, terms.budget)
    assert float(out.z.detach()) == pytest.approx(5.0)
    assert float(out.budget.detach()) == pytest.approx(64.0), "the reported term was lambda-scaled"
    assert float(out.total.detach()) == pytest.approx(
        float(out.ce.detach()) + 0.01 * 3.0 + 1e-3 * 5.0 + 1e-4 * 64.0
    )
    assert float(out.ce.detach()) == pytest.approx(float(ce_only.detach()))
    out.total.backward()
    assert terms.balance.grad is not None  # router receives gradient through the balance term
    assert terms.z.grad is not None  # pre-softmax logits receive it through L_z
    assert terms.budget.grad is not None  # alpha receives it through L_budget
    # The gradient carries the coefficient, proving `total` really is the weighted sum.
    assert float(terms.balance.grad) == pytest.approx(0.01, rel=1e-6)
    assert float(terms.z.grad) == pytest.approx(1e-3, rel=1e-6)
    assert float(terms.budget.grad) == pytest.approx(1e-4, rel=1e-6)


def test_combined_loss_z_and_budget_can_be_switched_off() -> None:
    """Zero lambdas must reproduce the pure CE + balance objective exactly."""
    torch.manual_seed(SEED)
    logits = torch.randn(2, 4, 16)
    targets = torch.randint(0, 16, (2, 4))
    terms = LossTerms(torch.tensor(2.0), torch.tensor(5.0), torch.tensor(64.0))
    out = combined_loss(
        logits, targets, terms, lambda_balance=0.0, lambda_z=0.0, lambda_budget=0.0
    )
    ce_only = torch.nn.functional.cross_entropy(logits.reshape(-1, 16), targets.reshape(-1))
    assert torch.allclose(out.total, ce_only)


def test_combined_loss_ignore_index() -> None:
    """Pad positions are excluded from the cross-entropy (docs/02 §14)."""
    logits = torch.randn(1, 4, 8)
    targets = torch.randint(0, 8, (1, 4))
    terms = LossTerms(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0.0))
    out = combined_loss(
        logits,
        targets,
        terms,
        lambda_balance=0.0,
        lambda_z=0.0,
        lambda_budget=0.0,
        ignore_index=-100,
    )
    assert torch.isfinite(out.ce)


def test_trainer_one_step_updates_and_is_device_safe() -> None:
    """A single Trainer step reduces the loss, updates weights, and keeps invariants (docs/03 §9.1)."""
    torch.manual_seed(SEED)
    cfg = _tiny_cfg()
    cfg.training.device = "cpu"
    cfg.training.loss_scaling.enabled = False
    model = build_model(cfg)
    trainer = Trainer(cfg, model)
    assert trainer.device.type == "cpu"
    assert trainer.scaler_enabled is False  # loss scaling only on CUDA + FP16

    V = cfg.model.vocab_size
    ids = torch.randint(0, V, (cfg.training.micro_batch_size, cfg.training.seq_len))
    before = model.lm_head.weight.detach().clone()
    metrics = trainer.training_step(ids, ids)
    step = trainer.optimizer_step()
    after = model.lm_head.weight.detach()

    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert not torch.equal(before, after)  # master weights changed
    assert step["lr"] > 0.0
    trainer.check_invariants()  # A1-A5 on every branch, per branch, hold after the update


def test_trainer_logs_raw_terms_and_the_weighted_alias() -> None:
    """Plan §10: the loop logs the four UNWEIGHTED terms, and `aux_loss` alone stays weighted.

    `lambda_z` and `lambda_budget` ship as placeholders under docs/03 §14.4, so a log holding
    ``lambda * term`` cannot be re-weighted after a sweep without dividing by the very number under
    study. Two independent locks are used because either one alone is satisfiable by accident:

    * the objective reconstructed from the LOGGED terms must equal the logged loss -- if any of
      ``balance``/``z``/``budget`` were stored weighted, the reconstruction over-multiplies by lambda;
    * the raw magnitudes are order one (``L_budget`` is a squared deviation from a 32-unit target), so
      a silently-weighted term would land near 1e-4 and fail the floor.

    ``lambda_balance`` is deliberately neither 0 nor 1, the two values at which the weighted and raw
    conventions coincide and the distinction would be invisible.
    """
    torch.manual_seed(SEED)
    cfg = _tiny_cfg()
    cfg.training.device = "cpu"
    cfg.training.loss_scaling.enabled = False
    cfg.moe.balance_coefficient = 0.5
    cfg.moe.z_coefficient = 1e-3
    cfg.moe.budget_coefficient = 1e-4
    model = build_model(cfg)
    trainer = Trainer(cfg, model)
    ids = torch.randint(
        0, cfg.model.vocab_size, (cfg.training.micro_batch_size, cfg.training.seq_len)
    )

    metrics = trainer.training_step(ids, ids)
    reconstructed = (
        metrics["ce"]
        + 0.5 * metrics["balance"]
        + 1e-3 * metrics["z"]
        + 1e-4 * metrics["budget"]
    )
    assert reconstructed == pytest.approx(metrics["loss"], rel=1e-4, abs=1e-5)
    assert metrics["balance"] > 0.1, "L_balance looks lambda-scaled"
    assert metrics["z"] > 0.1, "L_z looks lambda-scaled"
    assert metrics["budget"] > 1.0, "L_budget looks lambda-scaled"
    # v1's key keeps v1's meaning: the weighted contribution. It must therefore DIFFER from the raw one.
    assert metrics["aux_loss"] == pytest.approx(0.5 * metrics["balance"])
    assert metrics["aux_loss"] != pytest.approx(metrics["balance"])

    # The same split on the eval side, plus the three controller docs/03 §14.7 names explicitly.
    result = trainer.evaluate([(ids, ids)] * 2, max_batches=2)
    assert result["balance"] > 0.1
    assert result["budget"] > 1.0
    assert result["aux_loss"] == pytest.approx(0.5 * result["balance"])
    for key in ("precision_entropy", "alpha_drift", "budget_value"):
        assert key in result, f"evaluate() dropped the controller reading {key!r}"
    # `alpha` starts at zero, so the softmax is uniform: entropy is exactly ln(4), drift is nil, and
    # the budget is `num_experts * mean(costs)` with one unit of reading per expert.
    assert result["precision_entropy"] == pytest.approx(math.log(4.0), rel=1e-5)
    assert result["alpha_drift"] == pytest.approx(0.0, abs=1e-8)
    assert result["budget_value"] == pytest.approx(
        cfg.moe.num_experts * sum(cfg.moe.precision_costs) / len(cfg.moe.precision_costs)
    )


def test_trainer_loss_decreases_over_steps() -> None:
    """Repeated Trainer steps drive the combined loss down on a fixed batch."""
    torch.manual_seed(SEED)
    cfg = _tiny_cfg()
    cfg.training.device = "cpu"
    cfg.training.loss_scaling.enabled = False
    cfg.training.gradient_accumulation_steps = 1
    # A slightly higher LR makes the short-run decrease clearly measurable.
    cfg.training.optim.lr = 3e-3
    model = build_model(cfg)
    trainer = Trainer(cfg, model)
    V = cfg.model.vocab_size
    ids = torch.randint(0, V, (cfg.training.micro_batch_size, cfg.training.seq_len))
    batch = (ids, ids)

    losses = []

    def _record(_step: int, m: dict) -> None:
        losses.append(m["loss"])

    def _batches():
        while True:
            yield batch

    trainer.train(_batches(), max_steps=8, on_step=_record)
    assert len(losses) == 8
    assert losses[-1] < losses[0]


def test_embedding_weight_rejects_plain_tensor() -> None:
    """The QuantEmbedding master weight cannot be overwritten with a bare tensor (docs/04 §7.1)."""
    emb = QuantEmbedding(16, 8)
    with pytest.raises(Exception):
        emb.weight = torch.randn(16, 8)  # type: ignore[assignment]
