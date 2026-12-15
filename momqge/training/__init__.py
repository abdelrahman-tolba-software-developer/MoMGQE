"""Training package for MoMGQE.

Re-exports the pieces a driver needs to run quantization-aware training per docs/03:
the optimizer builder, the learning-rate schedule, the combined loss, and the training-loop
:class:`Trainer`.

Importing this package pulls in :mod:`torch` (through :mod:`momgqe.models` and
:mod:`momgqe.training.loop`). The package root ``momgqe`` stays torch-free by convention;
code that trains imports :mod:`momgqe.training` explicitly.
"""

from __future__ import annotations

from momgqe.training.checkpoint import build_manifest, load_checkpoint, save_checkpoint, write_manifest
from momgqe.training.loop import Trainer
from momgqe.training.loss import LossOutput, combined_loss
from momgqe.training.optim import build_adamw, param_groups
from momgqe.training.schedule import WarmupCosineSchedule

__all__ = [
    "LossOutput",
    "Trainer",
    "WarmupCosineSchedule",
    "build_adamw",
    "build_manifest",
    "combined_loss",
    "load_checkpoint",
    "param_groups",
    "save_checkpoint",
    "write_manifest",
]
