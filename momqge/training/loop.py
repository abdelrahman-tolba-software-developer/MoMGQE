"""The MoMQGE-LP QAT training loop skeleton (docs/03 §9, §14.4-§14.7).

One optimizer step performs, in order (docs/03 §9.1):

1. forward under FP16 autocast, producing logits, the three raw auxiliary terms, and telemetry;
2. the combined loss ``CE + lambda_balance * L_balance + lambda_z * L_z + lambda_budget * L_budget``
   (docs/03 §14.4);
3. ``backward`` with dynamic loss scaling (FP16 gradients underflow near 6e-8, so the loss is
   scaled before ``backward`` — docs/04 §4);
4. un-scale and a single global-norm gradient clip (docs/03 §8);
5. an AdamW update of the FP32 latent master weights (never the quantized values, docs/03 §6.4),
   with the controller's ``alpha`` in its own zero-decay group (docs/03 §14.6);
6. the invariant assertions and telemetry the protocol requires (docs/03 §11.1, docs/04 §8.5, §14.5).

Gradient accumulation is supported so a small micro-batch can realize the documented global
batch. The loop is deliberately device-generic: the loss scaler is only enabled on CUDA +
FP16, because CPU/MPS autocast has no underflow to protect against.

**Host synchronization is rationed.** Every ``.item()`` stalls the CPU until the device queue drains,
and v2 adds roughly thirty telemetry reductions per forward on top of v1's twelve. The model therefore
returns its per-layer numbers as on-device 0-dim tensors and transfers them once; this file likewise
bundles the five loss scalars into a single transfer instead of five. The stage policy is *not* here:
:meth:`Trainer.set_precision_stage` is a lever that a driver script pulls, so that the Stage 1-4
curriculum stays out of the library (docs/01 §13.6 D5-D8).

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

from momqge.config.schema import RunConfig
from momqge.quantization.invariants import check_all_invariants
from momqge.quantization.layers import Int8Linear, PrecisionLinear
from momqge.training.checkpoint import load_checkpoint as _load_checkpoint
from momqge.training.checkpoint import save_checkpoint as _save_checkpoint
from momqge.training.loss import combined_loss
from momqge.training.optim import build_adamw
from momqge.training.schedule import WarmupCosineSchedule
from momqge.utils.device import autocast_context, resolve_device
from momqge.utils.logging import get_logger

__all__ = ["Trainer"]

_LOGGER = get_logger(__name__)


class Trainer:
    """Owns the optimizer, schedule, loss scaler, and step logic for one MoMQGE-LP run."""

    def __init__(self, cfg: RunConfig, model: nn.Module) -> None:
        """Move the model to the resolved device and build the training state.

        Args:
            cfg: The resolved run configuration.
            model: A :class:`~momqge.models.transformer.MoMQGE` (or compatible) instance.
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
        # Three coefficients, three terms (docs/03 §14.4). `balance_coefficient` is v1's single
        # auxiliary coefficient, renamed: with three auxiliary terms, "aux" no longer identifies
        # which one a value weights.
        self.lambda_balance = float(cfg.moe.balance_coefficient)
        self.lambda_z = float(cfg.moe.z_coefficient)
        self.lambda_budget = float(cfg.moe.budget_coefficient)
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
            Per-micro-batch metrics: the four UNWEIGHTED terms plus the total, and the routing and
            precision telemetry. Every term is reported raw rather than only weighted, so a lambda can
            be retuned from a finished run's log instead of by rerunning it (docs/03 §7.5).
        """
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)
        with autocast_context(self.device, self.cfg.training.amp_dtype):
            logits, losses, model_metrics = self.model(inputs)
            out = combined_loss(
                logits,
                targets,
                losses,
                lambda_balance=self.lambda_balance,
                lambda_z=self.lambda_z,
                lambda_budget=self.lambda_budget,
                ignore_index=self._pad_id(),
            )
        scaled = out.total / self.grad_accum
        self.scaler.scale(scaled).backward()
        # One host transfer for the five loss scalars: `torch.stack(...).tolist()` synchronizes once,
        # five separate `.item()` calls would synchronize five times.
        total, ce, balance, z, budget = torch.stack(
            [
                out.total.detach().reshape(()),
                out.ce.detach().reshape(()),
                out.balance.detach().reshape(()),
                out.z.detach().reshape(()),
                out.budget.detach().reshape(()),
            ]
        ).tolist()
        step_metrics: Dict[str, float] = {
            "loss": total,
            "ce": ce,
            # The RAW terms, per plan §10: lambda_z / lambda_budget are placeholder values under
            # study, so a sweep must be able to re-weight them from an existing run's logs.
            "balance": balance,
            "z": z,
            "budget": budget,
            # v1 logged the WEIGHTED balance contribution under this key, so the alias keeps the
            # weighting to stay dashboard-compatible (docs/05 §9).
            "aux_loss": self.lambda_balance * balance,
        }
        step_metrics.update({f"routing_{k}": float(v) for k, v in model_metrics.items()})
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
        """Assert the fake-quant invariants on every quantized weight branch in the model.

        Two walks, because the two layers have different shapes:

        * :class:`~momqge.quantization.layers.Int8Linear` (the attention projections) exposes one
          INT8 weight table and is checked exactly as in v1, so the byte-identical path keeps being
          asserted by the same code that asserted it before (docs/04 §14.4);
        * :class:`~momqge.quantization.layers.PrecisionLinear` exposes FOUR tables through
          :meth:`branch_reports`, each with its own ``qmin``/``qmax``, and each is asserted on its own.

        **The branches are asserted, never the mixture.** ``W_eff = sum_b P_b Q_b(W)`` is a dense FP32
        tensor whose values lie in no level set at all, so applying A1/A2 to it fails by construction
        (docs/04 §14.5). Only in hard mode, where the mixture degenerates to a single one-hot branch,
        does ``W_eff`` itself become a grid value -- and there the branch check is the same check.

        Args:
            tol: Optional explicit grid tolerance; ``None`` uses each dtype-derived default. Ternary
                always keeps ``0.0``: docs/04 §8.5 makes A1 a zero-slack assertion, and it is the one
                invariant that a scale-drift bug cannot survive.

        Raises:
            AssertionError: If any quantized branch violates its invariant.
        """
        quant_cfg = self.cfg.quantization
        checked = 0
        for module in self.model.modules():
            if isinstance(module, Int8Linear):
                kwargs: Dict[str, object] = {
                    "qmin": quant_cfg.int8_weight_qmin,
                    "qmax": quant_cfg.int8_weight_qmax,
                }
                if tol is not None:
                    kwargs["tol"] = tol
                check_all_invariants(
                    module.dequantized_weight(), module.weight_scale(), "int8", **kwargs
                )
                checked += 1
            elif isinstance(module, PrecisionLinear):
                for name, w_hat, scale in module.branch_reports():
                    kwargs = {} if tol is None else {"tol": tol}
                    check_all_invariants(w_hat, scale, name, **kwargs)
                    checked += 1
        _LOGGER.debug("checked quantization invariants on %d branches", checked)

    def set_precision_stage(
        self, *, hard: Optional[bool] = None, temperature: Optional[float] = None
    ) -> None:
        """Move the precision controller along the docs/03 §14.6 stage ladder.

        This is the whole stage machinery v2 ships: two mutable attributes on the controller and a
        driver that decides when to change them. There is deliberately no stage enum, no state machine
        and no config field, because the *policy* (when to anneal ``tau``, when to harden) belongs to
        the run driver, not to the library.

        Args:
            hard: Set ``PrecisionController.hard``; ``None`` leaves it alone. ``True`` switches the
                mixture to a one-hot selection, after which only the chosen branch is evaluated and
                the other three entries of ``alpha`` stop receiving gradient (docs/05 §13.10) -- that
                is expected, not a bug to fix.
            temperature: Set ``PrecisionController.tau``; ``None`` leaves it alone. Lowering it sharpens
                the soft mixture. It MUST stay positive.

        Raises:
            ValueError: If ``temperature`` is not positive.
        """
        controller = getattr(self.model, "precision", None)
        if controller is None:
            raise ValueError(
                "this model has no `precision` controller, so it has no precision stage to set"
            )
        if temperature is not None:
            if temperature <= 0:
                raise ValueError(f"temperature MUST be > 0, got {temperature}")
            controller.tau = float(temperature)
        if hard is not None:
            controller.hard = bool(hard)

    def precision_stage(self) -> Dict[str, object]:
        """Report the controller's current stage settings.

        Returns:
            ``{"hard", "temperature", "selected"}`` -- the two runtime flags plus the level name each
            expert's argmax currently selects.
        """
        controller = getattr(self.model, "precision", None)
        if controller is None:
            return {"hard": False, "temperature": 0.0, "selected": []}
        return {
            "hard": bool(controller.hard),
            "temperature": float(controller.tau),
            "selected": controller.selected_names(),
        }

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
        """Compute held-out cross-entropy, perplexity, and routing/precision telemetry.

        Args:
            batches: An iterable of ``(inputs, targets)`` validation micro-batches.
            max_batches: Cap on how many batches to score.

        Returns:
            ``{"val_loss", "val_ce", "val_ppl", "balance", "z", "budget"}`` -- the last three RAW and
            unweighted (plan §10) -- plus averaged ``routing_*`` telemetry and the precision-controller
            readings ``precision_entropy``, ``alpha_drift`` and ``budget_value`` under their own names
            (docs/05 §13.9, docs/03 §14.7). ``val_ppl`` is ``exp(val_ce)``. ``aux_loss`` keeps v1's
            meaning: the WEIGHTED balance contribution.
        """
        self.model.eval()
        n = 0
        ce_sum = 0.0
        loss_sum = 0.0
        balance_sum = 0.0
        z_sum = 0.0
        budget_sum = 0.0
        routing: Dict[str, float] = {}
        for inputs, targets in batches:
            if n >= max_batches:
                break
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            with autocast_context(self.device, self.cfg.training.amp_dtype):
                logits, losses, metrics = self.model(inputs)
                out = combined_loss(
                    logits,
                    targets,
                    losses,
                    lambda_balance=self.lambda_balance,
                    lambda_z=self.lambda_z,
                    lambda_budget=self.lambda_budget,
                    ignore_index=self._pad_id(),
                )
            # One transfer for the five scalars, then the already-transferred telemetry dict.
            scalars = torch.stack(
                [
                    out.total.detach().reshape(()),
                    out.ce.detach().reshape(()),
                    losses.balance.detach().reshape(()),
                    losses.z.detach().reshape(()),
                    losses.budget.detach().reshape(()),
                ]
            ).tolist()
            loss_sum += scalars[0]
            ce_sum += scalars[1]
            balance_sum += scalars[2]
            z_sum += scalars[3]
            budget_sum += scalars[4]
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
            "balance": balance_sum / n,
            "z": z_sum / n,
            "budget": budget_sum / n,
            # v1's key carried the WEIGHTED contribution, exactly as in `training_step`.
            "aux_loss": self.lambda_balance * balance_sum / n,
        }
        result.update({f"routing_{k}": v / n for k, v in routing.items()})
        # docs/03 §14.7 names these three readings as the eval-time evidence that the controller is
        # doing something, so they are returned under their own names as well as the `routing_*`
        # mirror. They are model-level scalars, so averaging them across batches is meaningful.
        for key in ("precision_entropy", "alpha_drift", "budget_value"):
            if key in routing:
                result[key] = routing[key] / n
        return result

    def _pad_id(self) -> Optional[int]:
        """Return the pad token id to ignore in the loss, if the config defines one.

        Returns:
            ``data.pad_token`` id when the data pipeline pinned one; ``None`` otherwise. The
            schema stores ``pad_token`` as a string, so this returns ``None`` and callers pass
            explicit targets; it exists as the single hook for a real pipeline to override.
        """
        return None
