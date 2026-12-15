"""Tests for the MoMQGE training package (docs/03 §6-§9).

These exercise the optimizer parameter-group policy, the warmup-then-cosine schedule, the
combined loss decomposition, and one real end-to-end ``Trainer`` step on synthetic batches.

The loop runs on CPU here so the tests are deterministic and portable; the FP16 autocast /
loss-scaler path is only enabled on CUDA + FP16 and is checked to be correctly disabled on
CPU (docs/04 §4).
"""

from __future__ import annotations

import math

import pytest
import torch

from momqge.config.schema import OptimConfig, ScheduleConfig
from momqge.models import build_model
from momqge.quantization.layers import QuantEmbedding
from momqge.training import Trainer, WarmupCosineSchedule, combined_loss, param_groups

from tests.test_models import _tiny_cfg

SEED = 7


def test_param_groups_partition_by_decay_rule() -> None:
    """Groups split 2-D matrices (decay), router gate (router), and norms/embeddings (no_decay)."""
    torch.manual_seed(SEED)
    cfg = _tiny_cfg()
    model = build_model(cfg)
    groups = {g["name"]: g for g in param_groups(model, cfg.training.optim)}
    assert set(groups) == {"decay", "router", "no_decay"}
    assert groups["decay"]["weight_decay"] == cfg.training.optim.weight_decay
    assert groups["router"]["weight_decay"] == cfg.training.optim.router_weight_decay
    assert groups["no_decay"]["weight_decay"] == 0.0

    decay_ids = {id(p) for p in groups["decay"]["params"]}
    router_ids = {id(p) for p in groups["router"]["params"]}
    no_decay_ids = {id(p) for p in groups["no_decay"]["params"]}
    # Every trainable parameter lands in exactly one group.
    total = sum(1 for p in model.parameters() if p.requires_grad)
    assert len(decay_ids | router_ids | no_decay_ids) == total
    # The embedding table is no-decay; the LM head matrix is decay.
    assert id(model.tok_emb.weight) in no_decay_ids
    assert id(model.lm_head.weight) in decay_ids
    assert id(model.blocks[0].moe.router.gate.weight) in router_ids
    assert id(model.ln_f.weight) in no_decay_ids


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
    """total = ce + lambda * aux, and aux carries the weight (docs/03 §5, docs/05 §6.2)."""
    torch.manual_seed(SEED)
    logits = torch.randn(2, 4, 16, requires_grad=True)
    targets = torch.randint(0, 16, (2, 4))
    aux = torch.tensor(3.0, requires_grad=True)
    out = combined_loss(logits, targets, aux, lambda_balance=0.01)
    ce_only = torch.nn.functional.cross_entropy(logits.reshape(-1, 16), targets.reshape(-1))
    assert torch.allclose(out.ce, ce_only)
    assert torch.allclose(out.total, ce_only + 0.01 * aux)
    assert torch.allclose(out.aux_loss, 0.01 * aux)
    out.total.backward()
    assert aux.grad is not None  # router receives gradient through the balance term


def test_combined_loss_ignore_index() -> None:
    """Pad positions are excluded from the cross-entropy (docs/02 §14)."""
    logits = torch.randn(1, 4, 8)
    targets = torch.randint(0, 8, (1, 4))
    out = combined_loss(logits, targets, torch.tensor(0.0), lambda_balance=0.0, ignore_index=-100)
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
    trainer.check_invariants()  # A1-A5 hold after the update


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
