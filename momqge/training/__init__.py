"""Training package for MoMQGE.

Re-exports the pieces a driver needs to run quantization-aware training per docs/03:
the optimizer builder, the learning-rate schedule, the combined loss, and the training-loop
:class:`Trainer`.

Importing this package pulls in :mod:`torch` (through :mod:`momqge.models` and
:mod:`momqge.training.loop`). The package root ``momqge`` stays torch-free by convention;
code that trains imports :mod:`momqge.training` explicitly.
"""

from __future__ import annotations

from momqge.training.checkpoint import build_manifest, load_checkpoint, save_checkpoint, write_manifest
from momqge.training.loop import Trainer
from momqge.training.loss import LossOutput, combined_loss
from momqge.training.optim import build_adamw, param_groups
from momqge.training.schedule import WarmupCosineSchedule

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
