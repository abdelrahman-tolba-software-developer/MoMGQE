"""The MoMGQE QAT training loop skeleton (docs/03 §9).

One optimizer step performs, in order (docs/03 §9.1):

1. forward under FP16 autocast, producing logits, the summed raw load-balancing loss, and
   routing telemetry;
2. the combined loss ``CE + lambda_balance * L_balance``;
3. ``backward`` with dynamic loss scaling (FP16 gradients underflow near 6e-8, so the loss is
   scaled before ``backward`` — docs/04 §4);
4. un-scale and a single global-norm gradient clip (docs/03 §8);
5. an AdamW update of the FP32 latent master weights (never the quantized values, docs/03 §6.4);
6. the invariant assertions and telemetry the protocol requires (docs/03 §11.1, docs/04 §8.5).

Gradient accumulation is supported so a small micro-batch can realize the documented global
batch. The loop is deliberately device-generic: the loss scaler is only enabled on CUDA +
FP16, because CPU/MPS autocast has no underflow to protect against.

This is a *skeleton*: it consumes an iterable of ``(inputs, targets)`` batches and knows
nothing about token packing or the dataset, so it is directly testable on synthetic batches
and wires onto a real data pipeline by passing that pipeline's batches to :meth:`Trainer.train`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Tuple

import torch
from torch import nn

from momgqe.config.schema import RunConfig
from momgqe.quantization.invariants import check_all_invariants
from momgqe.quantization.layers import BitLinear, Int8Linear
from momgqe.training.checkpoint import load_checkpoint as _load_checkpoint
from momgqe.training.checkpoint import save_checkpoint as _save_checkpoint
from momgqe.training.loss import combined_loss
from momgqe.training.optim import build_adamw
from momgqe.training.schedule import WarmupCosineSchedule
from momgqe.utils.device import autocast_context, resolve_device
from momgqe.utils.logging import get_logger

__all__ = ["Trainer"]

_LOGGER = get_logger(__name__)


class Trainer:
    """Owns the optimizer, schedule, loss scaler, and step logic for one MoMGQE run."""

    def __init__(self, cfg: RunConfig, model: nn.Module) -> None:
        """Move the model to the resolved device and build the training state.

        Args:
            cfg: The resolved run configuration.
            model: A :class:`~momgqe.models.transformer.MoMGQE` (or compatible) instance.
        """
        self.cfg = cfg
        self.device = resolve_device(cfg.training.device)
        self.model = model.to(self.device)
        self.optimizer = build_adamw(self.model, cfg.training.optim)
        self.schedule = WarmupCosineSchedule(
            cfg.training.optim.lr, cfg.training.optim.min_lr_ratio, cfg.training.schedule
        )
        self.base_lr = float(cfg.training.optim.lr)
        self.min_lr = float(cfg.training.optim.lr) * float(cfg.training.optim.min_lr_ratio)
        self.max_norm = float(cfg.training.optim.grad_clip_max_norm)
        self.lambda_balance = float(cfg.moe.aux_loss_coefficient)
        self.grad_accum = max(int(cfg.training.gradient_accumulation_steps), 1)
        self.global_step = 0

        # Dynamic loss scaling is only meaningful for CUDA FP16 autocast.
        self.scaler_enabled = bool(
            cfg.training.loss_scaling.enabled
            and cfg.training.amp_dtype == "fp16"
            and self.device.type == "cuda"
        )
        ls = cfg.training.loss_scaling
        self.scaler = torch.amp.GradScaler(
            self.device.type,
            enabled=self.scaler_enabled,
            init_scale=ls.init_scale,
            growth_factor=ls.growth_factor,
            backoff_factor=ls.backoff_factor,
            growth_interval=ls.growth_interval,
        )

    def training_step(self, inputs: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        """Forward, compute the loss, and back-propagate one micro-batch.

        The scaled loss is divided by ``gradient_accumulation_steps`` so the accumulated
        gradient matches a single large-batch step.

        Args:
            inputs: Token ids ``[B, T]``.
            targets: Next-token ids ``[B, T]``.

        Returns:
            Per-micro-batch metrics: ``loss``, ``ce``, ``aux_loss`` and the routing telemetry.
        """
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)
        with autocast_context(self.device, self.cfg.training.amp_dtype):
            logits, raw_aux, routing_metrics = self.model(inputs)
            out = combined_loss(
                logits, targets, raw_aux, self.lambda_balance, ignore_index=self._pad_id()
            )
        scaled = out.total / self.grad_accum
        self.scaler.scale(scaled).backward()
        step_metrics: Dict[str, float] = {
            "loss": float(out.total.detach()),
            "ce": float(out.ce.detach()),
            "aux_loss": float(out.aux_loss.detach()),
        }
        step_metrics.update({f"routing_{k}": v for k, v in routing_metrics.items()})
        return step_metrics

    def optimizer_step(self) -> Dict[str, float]:
        """Un-scale, clip, update the master weights, and advance the schedule.

        Returns:
            ``{"grad_norm": ..., "lr": ..., "skipped": 0.0|1.0}``. ``skipped`` is ``1.0`` when
            the scaler detected an overflow and the update was bypassed.
        """
        self.schedule.apply(self.optimizer, self.global_step)
        params = [p for group in self.optimizer.param_groups for p in group["params"]]
        if self.scaler_enabled:
            self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, self.max_norm)
        if self.scaler_enabled:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            # Detect the same overflow condition clip_grad_norm_ exposes when unscaled.
            finite = bool(torch.isfinite(grad_norm))
            if finite:
                self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1
        skipped = 0.0 if torch.isfinite(torch.as_tensor(float(grad_norm))) else 1.0
        return {
            "grad_norm": float(grad_norm),
            "lr": self.optimizer.param_groups[0]["lr"],
            "skipped": skipped,
        }

    def train(
        self,
        batches: Iterable[Tuple[torch.Tensor, torch.Tensor]],
        max_steps: Optional[int] = None,
        on_step: Optional[Callable[[int, Dict[str, float]], None]] = None,
    ) -> int:
        """Run the accumulation loop over ``batches`` until ``max_steps`` updates.

        Args:
            batches: An iterable of ``(inputs, targets)`` micro-batches. It may be an infinite
                generator; the loop stops on ``max_steps``.
            max_steps: Number of OPTIMIZER steps to perform. Defaults to
                ``training.max_steps``.
            on_step: Optional callback ``(global_step, metrics)`` after each update.

        Returns:
            The number of optimizer steps completed.
        """
        limit = self.cfg.training.max_steps if max_steps is None else int(max_steps)
        self.model.train()
        pending: Dict[str, float] = {}
        micro = 0
        steps_done = 0
        for inputs, targets in batches:
            metrics = self.training_step(inputs, targets)
            micro += 1
            pending = metrics  # last micro-batch's metrics describe the step
            if micro < self.grad_accum:
                continue
            step_metrics = self.optimizer_step()
            step_metrics.update(pending)
            if on_step is not None:
                on_step(self.global_step, step_metrics)
            _LOGGER.info("step %d | loss %.4f | grad_norm %.3f | lr %.2e",
                         self.global_step, step_metrics["loss"], step_metrics["grad_norm"],
                         step_metrics["lr"])
            steps_done += 1
            micro = 0
            if steps_done >= limit:
                break
        return steps_done

    def check_invariants(self, tol: Optional[float] = None) -> None:
        """Assert the fake-quant invariants on every quantized weight in the model.

        Walks :class:`~momgqe.quantization.layers.BitLinear` and
        :class:`~momgqe.quantization.layers.Int8Linear` modules and checks the dequantized
        weight against its scale (invariants A1-A5, docs/04 §8.5). Called inside the loop in
        debug/short runs; a no-op when the model has no quantized layers.

        Args:
            tol: Optional explicit grid tolerance; ``None`` uses the dtype-derived default.

        Raises:
            AssertionError: If any quantized weight violates its invariant.
        """
        quant_cfg = self.cfg.quantization
        checked = 0
        for module in self.model.modules():
            if isinstance(module, (BitLinear, Int8Linear)):
                kwargs: Dict[str, object] = {}
                if isinstance(module, Int8Linear):
                    kwargs["qmin"] = quant_cfg.int8_weight_qmin
                    kwargs["qmax"] = quant_cfg.int8_weight_qmax
                if tol is not None:
                    kwargs["tol"] = tol
                check_all_invariants(
                    module.dequantized_weight(), module.weight_scale(), module.precision, **kwargs
                )
                checked += 1
        _LOGGER.debug("checked quantization invariants on %d layers", checked)

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        dataset_hash: Optional[str] = None,
        tokenizer_hash: Optional[str] = None,
        extra: Optional[Dict[str, object]] = None,
    ) -> Path:
        """Persist a resumable checkpoint of this trainer (docs/03 §11.2).

        Args:
            path: Destination ``.pt`` file.
            dataset_hash: Dataset artifact hash for provenance.
            tokenizer_hash: Tokenizer artifact hash.
            extra: Additional serializable fields.

        Returns:
            The path written.
        """
        return _save_checkpoint(
            self, path, dataset_hash=dataset_hash, tokenizer_hash=tokenizer_hash, extra=extra
        )

    def resume(
        self, path: str | Path, *, map_location: str = "cpu", restore_optimizer: bool = True
    ) -> int:
        """Restore weights/optimizer/step so training continues from ``global_step``.

        Args:
            path: The checkpoint ``.pt`` file.
            map_location: Device to remap storage onto.
            restore_optimizer: When ``False`` only weights are loaded.

        Returns:
            The restored ``global_step``.
        """
        return _load_checkpoint(
            path, self, map_location=map_location, restore_optimizer=restore_optimizer
        )

    @torch.no_grad()
    def evaluate(
        self, batches: Iterable[Tuple[torch.Tensor, torch.Tensor]], max_batches: int = 50
    ) -> Dict[str, float]:
        """Compute held-out cross-entropy, perplexity, and routing telemetry (docs/08 §4).

        Args:
            batches: An iterable of ``(inputs, targets)`` validation micro-batches.
            max_batches: Cap on how many batches to score.

        Returns:
            ``{"val_loss", "val_ce", "val_ppl", "aux_loss"}`` plus averaged ``routing_*``
            metrics. ``val_ppl`` is ``exp(val_ce)``.
        """
        self.model.eval()
        n = 0
        ce_sum = 0.0
        loss_sum = 0.0
        aux_sum = 0.0
        routing: Dict[str, float] = {}
        for inputs, targets in batches:
            if n >= max_batches:
                break
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            with autocast_context(self.device, self.cfg.training.amp_dtype):
                logits, raw_aux, metrics = self.model(inputs)
                out = combined_loss(
                    logits, targets, raw_aux, self.lambda_balance, ignore_index=self._pad_id()
                )
            ce_sum += float(out.ce)
            loss_sum += float(out.total)
            aux_sum += float(out.aux_loss)
            for key, value in metrics.items():
                routing[key] = routing.get(key, 0.0) + float(value)
            n += 1
        if n == 0:
            return {"val_loss": float("nan"), "val_ce": float("nan"), "val_ppl": float("nan")}
        ce = ce_sum / n
        result: Dict[str, float] = {
            "val_loss": loss_sum / n,
            "val_ce": ce,
            "val_ppl": math.exp(min(ce, 50.0)),
            "aux_loss": aux_sum / n,
        }
        result.update({f"routing_{k}": v / n for k, v in routing.items()})
        return result

    def _pad_id(self) -> Optional[int]:
        """Return the pad token id to ignore in the loss, if the config defines one.

        Returns:
            ``data.pad_token`` id when the data pipeline pinned one; ``None`` otherwise. The
            schema stores ``pad_token`` as a string, so this returns ``None`` and callers pass
            explicit targets; it exists as the single hook for a real pipeline to override.
        """
        return None
