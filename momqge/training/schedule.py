"""Learning-rate schedule for MoMQGE (docs/03 §7).

The reference schedule is warmup then cosine decay:

* over the first ``warmup_steps`` optimizer steps the LR ramps linearly from a small floor to
  the peak ``lr``. Warmup stabilizes Adam's second-moment estimate early and, here, gives the
  router time to settle before large updates reorganize the experts;
* for the remaining steps the LR follows a half-cosine from ``lr`` down to
  ``min_lr_ratio * lr``. The nonzero floor avoids a dead tail where the ternary STE has
  effectively vanished updates.

The class is optimizer-agnostic: :meth:`WarmupCosineSchedule.lr_at` is a pure function of the
step index, and :meth:`apply` writes it into every parameter group. This keeps the schedule
unit-testable without running training.
"""

from __future__ import annotations

import math

import torch

from momqge.config.schema import ScheduleConfig

__all__ = ["WarmupCosineSchedule"]


class WarmupCosineSchedule:
    """Linear warmup followed by half-cosine decay of the learning rate."""

    def __init__(self, base_lr: float, min_lr_ratio: float, cfg: ScheduleConfig) -> None:
        """Configure the schedule.

        Args:
            base_lr: Peak learning rate, ``training.optim.lr``.
            min_lr_ratio: Floor as a fraction of the peak, ``training.optim.min_lr_ratio``.
            cfg: The ``training.schedule`` section (``name``, ``warmup_steps``,
                ``total_steps``).

        Raises:
            ValueError: If ``cfg.name`` is not ``"warmup_then_cosine"``; only the reference
                schedule is implemented.
        """
        if cfg.name != "warmup_then_cosine":
            raise ValueError(
                f"training.schedule.name MUST be 'warmup_then_cosine', got {cfg.name!r}"
            )
        self.base_lr = float(base_lr)
        self.min_lr = float(base_lr) * float(min_lr_ratio)
        self.warmup_steps = int(cfg.warmup_steps)
        self.total_steps = max(int(cfg.total_steps), 1)

    def lr_at(self, step: int) -> float:
        """Return the learning rate for optimizer ``step`` (0-indexed).

        Args:
            step: The number of optimizer updates already applied.

        Returns:
            The learning rate in ``[min_lr, base_lr]``.
        """
        if step < 0:
            raise ValueError(f"step MUST be >= 0, got {step}")
        if self.warmup_steps > 0 and step < self.warmup_steps:
            # Ramp from a small positive floor to base_lr over the warmup window.
            progress = (step + 1) / self.warmup_steps
            return self.min_lr + (self.base_lr - self.min_lr) * progress
        decay_steps = max(self.total_steps - self.warmup_steps, 1)
        progress = min(max(step - self.warmup_steps, 0) / decay_steps, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine

    def apply(self, optimizer: torch.optim.Optimizer, step: int) -> float:
        """Scale every parameter group's LR by :meth:`lr_at` for ``step``.

        Each group carries an ``lr_scale`` set at construction (``1.0`` when absent) so the
        per-class learning-rate split of docs/03 §14.6 survives the schedule. Writing one absolute
        ``lr`` to every group -- which is what a naive ``apply`` does -- silently collapses experts,
        router and controller onto the same rate on the very first tick, and nothing downstream
        notices.

        Args:
            optimizer: The AdamW optimizer to retune.
            step: The current optimizer step index.

        Returns:
            The base learning rate that was applied, before per-group scaling.
        """
        lr = self.lr_at(step)
        for group in optimizer.param_groups:
            group["lr"] = lr * float(group.get("lr_scale", 1.0))
        return lr
