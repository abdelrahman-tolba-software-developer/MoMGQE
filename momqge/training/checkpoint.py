"""Checkpoint save/resume and the run manifest for MoMQGE (docs/03 §11).

A checkpoint MUST contain, per docs/03 §11.2:

* the LATENT FP32 master weights (``state_dict``) — NOT the quantized values, because the
  optimizer state refers to the latent weights and a quantized checkpoint cannot be resumed;
* the optimizer state (AdamW ``m``, ``v``, step count);
* the loss-scaler state (when FP16 dynamic scaling is active on CUDA);
* the schedule parameters and the current ``global_step`` (the warmup/cosine schedule is
  step-indexed, so restoring ``global_step`` resumes LR exactly);
* the FULL resolved config and run metadata (seeds, hardware, library versions, artifact hashes);
* the precision-controller state (``tau``, ``hard``, the selected level per expert, ``B_target``, the
  lambdas, the budget reading and BOTH cost conventions). ``alpha`` itself rides in ``state_dict`` as
  an ``nn.Parameter`` and is deliberately NOT duplicated in the metadata, so there is exactly one
  copy of it that can disagree with the other.

The run manifest (§11.4) is a separate, small JSON that records the provenance needed to audit
the "identical across variants" claims; it does not carry the weights.
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from momqge.utils.device import describe_hardware, resolve_device
from momqge.utils.logging import get_logger

__all__ = ["build_manifest", "load_checkpoint", "save_checkpoint", "write_manifest"]

_LOGGER = get_logger(__name__)
# Format version 2 is the MoMQGE-LP (v2) layout: a model-level ``precision.alpha`` parameter, four
# expert precision branches, and the controller metadata under ``precision``.
_CHECKPOINT_FORMAT_VERSION = 2
# v1 checkpoints MUST be rejected rather than resumed. Bumping the version alone is not enough:
# the check below is an upper bound, so a v1 payload (version 1) would sail through and then fail
# deep inside ``load_state_dict`` with a wall of missing ``precision.alpha`` / ``*.net.*`` keys --
# or worse, resume a hardened run with the controller silently re-initialized to zeros. A lower
# bound turns that into one readable error.
_MIN_SUPPORTED_CHECKPOINT_VERSION = 2
# Number of precision branches, repeated here as a plain literal so this module does not import the
# model package just to validate a checkpoint (docs/04 §14.2 fixes it at four).
_NUM_PRECISION_BRANCHES = 4


def _library_versions() -> Dict[str, str]:
    """Return installed versions of the libraries that affect numerics (docs/03 §11.3).

    Returns:
        A mapping of package name to version string; ``"absent"`` for optional packages.
    """
    versions: Dict[str, str] = {"python": platform.python_version()}
    try:
        import torch

        versions["torch"] = torch.__version__
    except Exception:  # noqa: BLE001 - torch is expected but be defensive in metadata
        versions["torch"] = "absent"
    try:
        import numpy

        versions["numpy"] = numpy.__version__
    except Exception:  # noqa: BLE001
        versions["numpy"] = "absent"
    return versions


def _precision_state(model: object, config: object) -> Dict[str, object]:
    """Collect the precision-controller metadata that ``state_dict`` cannot carry.

    Args:
        model: The live model; read for its ``precision`` attribute if it has one.
        config: The resolved ``RunConfig``; read for the lambdas, the router widths and the budget
            target, which are run policy rather than module state.

    Returns:
        A JSON-safe mapping with ``present`` plus the fields docs/04 §14.6 requires to be recorded:
        ``tau``, ``hard``, ``selected_levels``, ``selected_bits``, ``budget_target``,
        ``budget_reading``, ``lambda_balance``/``lambda_z``/``lambda_budget``, ``router_widths`` and
        BOTH cost conventions. ``present`` is ``False`` for a model without a controller, so the
        checkpoint never lies about having one.
    """
    controller = getattr(model, "precision", None)
    moe = getattr(config, "moe", None)
    state: Dict[str, object] = {
        "present": controller is not None,
        # Reading 2 of docs/03 §14.5: the budget is measured over the expert POOL with u_e = 1, not
        # over traffic. Recorded as a literal so a resume can tell which reading produced the numbers.
        "budget_reading": "pool",
        "lambda_balance": float(getattr(moe, "balance_coefficient", 0.0)),
        "lambda_z": float(getattr(moe, "z_coefficient", 0.0)),
        "lambda_budget": float(getattr(moe, "budget_coefficient", 0.0)),
        "router_widths": [
            int(getattr(moe, "router_hidden", 0)),
            int(getattr(moe, "router_hidden_2", 0)),
        ],
    }
    if controller is None:
        return state

    from momqge.quantization.ste import (  # local import: keeps this module importable without torch
        PRECISION_CHOICES,
        PRECISION_COSTS_PHYSICAL,
        PRECISION_COSTS_THEORETICAL,
    )

    selected = controller.selected_names()
    physical = list(PRECISION_COSTS_PHYSICAL)
    state.update(
        {
            "tau": float(controller.tau),
            "hard": bool(controller.hard),
            "num_experts": int(controller.num_experts),
            "choices": list(PRECISION_CHOICES),
            "selected_levels": selected,
            # "bits" is in the SAME convention the controller optimizes against, so a reader can
            # reconstruct `budget_value` from the checkpoint alone.
            "selected_bits": [float(controller.costs[PRECISION_CHOICES.index(name)]) for name in selected],
            "budget_target": float(controller.budget_target),
            "costs_used": list(controller.costs),
            "costs_physical": physical,
            "costs_theoretical": list(PRECISION_COSTS_THEORETICAL),
            "cost_convention": (
                "physical"
                if controller.costs == tuple(physical)
                else "theoretical"
                if controller.costs == tuple(PRECISION_COSTS_THEORETICAL)
                else "custom"
            ),
            # Reported side by side and never summed: mixing the two into one figure is what
            # docs/04 §14.7 forbids.
            "budget_value_selected": sum(
                float(controller.costs[PRECISION_CHOICES.index(name)]) for name in selected
            ),
            "budget_value_theoretical_selected": sum(
                float(PRECISION_COSTS_THEORETICAL[PRECISION_CHOICES.index(name)]) for name in selected
            ),
        }
    )
    return state


def save_checkpoint(
    trainer: object,
    path: str | Path,
    *,
    dataset_hash: Optional[str] = None,
    tokenizer_hash: Optional[str] = None,
    extra: Optional[Dict[str, object]] = None,
) -> Path:
    """Write a resumable checkpoint from a live :class:`Trainer`.

    Args:
        trainer: The :class:`momqge.training.loop.Trainer` (duck-typed on purpose so this module
            does not import the loop, avoiding an import cycle).
        path: Destination ``.pt`` file.
        dataset_hash: Hash of the dataset artifact, recorded for provenance.
        tokenizer_hash: Hash of the tokenizer artifact.
        extra: Any additional serializable fields to embed.

    Returns:
        The path written.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    model = getattr(trainer, "model")
    optimizer = getattr(trainer, "optimizer")
    scaler = getattr(trainer, "scaler")
    scaler_enabled = bool(getattr(trainer, "scaler_enabled", False))
    config = getattr(trainer, "cfg")

    payload: Dict[str, object] = {
        "format_version": _CHECKPOINT_FORMAT_VERSION,
        "step": int(getattr(trainer, "global_step")),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler_enabled else None,
        # Metadata is JSON-normalized to plain primitives so a safe (weights_only=True)
        # load never encounters a non-allowlisted Python type such as TorchVersion.
        "config": _plain(config.to_dict()),
        "schedule": _plain(
            {
                "base_lr": float(getattr(trainer, "base_lr")),
                "min_lr": float(getattr(trainer, "min_lr")),
                "global_step": int(getattr(trainer, "global_step")),
            }
        ),
        # The precision decision is run policy AND learned state at once: `alpha` resumes through
        # `model` above, but `tau`/`hard` are plain attributes that a `load_state_dict` will not
        # restore, so they are recorded explicitly (docs/04 §14.6).
        "precision": _plain(_precision_state(model, config)),
        "meta": _plain(
            {
                "seed": getattr(config, "seed", None),
                "saved_at": datetime.now(timezone.utc).isoformat(),
                "hardware": describe_hardware(getattr(trainer, "device", resolve_device("auto"))),
                "library_versions": _library_versions(),
                "dataset_hash": dataset_hash,
                "tokenizer_hash": tokenizer_hash,
                "extra": extra or {},
            }
        ),
    }
    torch = _torch()
    torch.save(payload, target)
    _LOGGER.info("checkpoint written: %s (step %d)", target, payload["step"])
    return target


def load_checkpoint(
    path: str | Path,
    trainer: object,
    *,
    map_location: str = "cpu",
    restore_optimizer: bool = True,
) -> int:
    """Restore model/optimizer/step into a live :class:`Trainer` for a resume.

    Args:
        path: The checkpoint ``.pt`` file.
        trainer: The target :class:`momqge.training.loop.Trainer` (already built on the run
            device, with a compatible architecture).
        map_location: Device to remap storage onto.
        restore_optimizer: When ``False`` only weights are loaded (fine-tuning a fresh run).

    Returns:
        The restored ``global_step`` (the next step continues from ``global_step + 1``).

    Raises:
        FileNotFoundError: If ``path`` is missing.
        ValueError: If the checkpoint format version is outside the supported range (a v1 fixed-pool
            checkpoint is rejected here rather than resuming with missing keys), if
            ``precision.alpha`` is absent or misshapen, or if the recorded expert inventory disagrees
            with the model's.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"checkpoint not found: {source}")
    torch = _torch()
    # weights_only=True is safe here: a checkpoint stores only tensors and primitive
    # dict/list/str/int/float/None metadata (never pickled Python objects), so it cannot
    # execute arbitrary code on load.
    payload = torch.load(source, map_location=map_location, weights_only=True)
    version = int(payload.get("format_version", 0))
    if version > _CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"checkpoint format_version {version} is newer than supported {_CHECKPOINT_FORMAT_VERSION}"
        )
    if version < _MIN_SUPPORTED_CHECKPOINT_VERSION:
        raise ValueError(
            f"checkpoint format_version {version} is a v1 (fixed-pool) MoMQGE checkpoint and cannot be "
            f"resumed by MoMQGE-LP (needs >= {_MIN_SUPPORTED_CHECKPOINT_VERSION}): v2 renamed the router "
            "parameter tree (gate -> net.0/1/3), replaced the two expert pools with one homogeneous "
            "inventory, and added a model-level `precision.alpha`. Refusing to resume rather than "
            "loading a partial state. Re-train from scratch or convert offline."
        )
    model = getattr(trainer, "model")
    _assert_precision_alpha(payload["model"], model)
    model.load_state_dict(payload["model"])
    _restore_precision_state(model, payload.get("precision"))
    if restore_optimizer:
        getattr(trainer, "optimizer").load_state_dict(payload["optimizer"])
        scaler_state = payload.get("scaler")
        if scaler_state is not None and bool(getattr(trainer, "scaler_enabled", False)):
            getattr(trainer, "scaler").load_state_dict(scaler_state)
        trainer.global_step = int(payload.get("step", 0))  # type: ignore[attr-defined]
    _LOGGER.info("checkpoint restored: %s (resumed at step %d)", source, trainer.global_step)
    return int(trainer.global_step)  # type: ignore[no-any-return]


def _assert_precision_alpha(state: Dict[str, object], model: object) -> None:
    """Require a version-2 checkpoint to carry ``precision.alpha`` with shape ``[E, 4]``.

    A v2 payload without the controller tensor is either a hand-edited file or a checkpoint written
    by a build that dropped it; resuming from one would silently restart the precision decision from
    the all-zero (uniform) init while every other weight came back trained.

    Args:
        state: The checkpoint's ``model`` state-dict.
        model: The target model, read for ``precision.num_experts`` when it has a controller.

    Raises:
        ValueError: If ``precision.alpha`` is absent or has the wrong shape.
    """
    alpha = state.get("precision.alpha")
    if alpha is None:
        raise ValueError(
            "checkpoint has no `precision.alpha`, so the learned precision decision would be lost on "
            "resume; a MoMQGE-LP checkpoint MUST carry the controller parameter"
        )
    shape = tuple(alpha.shape)  # type: ignore[attr-defined]
    if len(shape) != 2 or int(shape[1]) != _NUM_PRECISION_BRANCHES:
        raise ValueError(
            f"checkpoint `precision.alpha` has shape {shape}, expected [E, {_NUM_PRECISION_BRANCHES}]"
        )
    num_experts = int(getattr(getattr(model, "precision", None), "num_experts", shape[0]))
    if int(shape[0]) != num_experts:
        raise ValueError(
            f"checkpoint `precision.alpha` covers {int(shape[0])} experts but the model has "
            f"{num_experts}; the inventory changed between save and resume"
        )


def _restore_precision_state(model: object, recorded: Optional[Dict[str, object]]) -> None:
    """Re-apply the non-tensor controller policy (``tau``, ``hard``) recorded in a checkpoint.

    Args:
        model: The target model.
        recorded: The checkpoint's ``precision`` block; ``None``/absent is a no-op, so a metadata-free
            v2 payload still resumes weights.
    """
    controller = getattr(model, "precision", None)
    if controller is None or not recorded:
        return
    if recorded.get("present") and recorded.get("tau") is not None:
        controller.tau = float(recorded["tau"])  # type: ignore[attr-defined]
    if recorded.get("present") and recorded.get("hard") is not None:
        # Restoring this matters: resuming a Stage-4 run in soft mode would quietly resume mixing
        # precisions again instead of continuing at the hardened single level per expert.
        controller.hard = bool(recorded["hard"])  # type: ignore[attr-defined]


def _parameter_accounting(model: object, config: object) -> Dict[str, object]:
    """Report resident vs per-token parameters, and the bit budget under BOTH conventions.

    Step 15's requirement is that ``utils/params.py`` be consumed rather than merely correct: a
    manifest that never prints the budget is how a wrong one reaches a paper. The two bit conventions
    are emitted side by side and never summed (docs/04 §14.7), and the learned distribution is read
    from the live controller when one exists -- otherwise the uniform ``alpha = 0`` step-0 figure is
    used, which is the honest pre-training number.

    Args:
        model: The trained model, or ``{}`` when unavailable.
        config: The resolved ``RunConfig``.

    Returns:
        A JSON-safe mapping, or ``{"present": False}`` when ``config`` has no MoE section.
    """
    from momqge.utils.params import (  # local import: keeps this module importable without torch
        active_parameters_per_token,
        bit_budget,
        count_parameters,
        parameter_breakdown,
    )

    if getattr(config, "moe", None) is None:
        return {"present": False}

    controller = getattr(model, "precision", None)
    config_experts = int(getattr(config.moe, "num_experts", 0))  # type: ignore[attr-defined]
    probs = controller.probabilities() if controller is not None else None
    source = "uniform_init"
    if probs is not None and len(probs) == config_experts:
        source = "learned"
    elif probs is not None:
        # A model whose controller disagrees with the config is a real bug, but crashing here would
        # discard an otherwise-complete manifest, so the budget falls back to the uniform figure and
        # is labelled as such.
        _LOGGER.warning(
            "controller describes %d experts but config has %d: reporting the uniform bit budget",
            len(probs),
            config_experts,
        )
        probs = None
    accounting: Dict[str, object] = {
        "present": True,
        "resident": count_parameters(model, trainable_only=False) if hasattr(model, "parameters") else None,
        "trainable": count_parameters(model, trainable_only=True) if hasattr(model, "parameters") else None,
        "active_per_token": active_parameters_per_token(config),  # type: ignore[arg-type]
        "bit_budget": bit_budget(config, probs),  # type: ignore[arg-type]
        "bit_budget_source": source,
    }
    if hasattr(model, "parameters"):
        accounting["breakdown"] = parameter_breakdown(model)  # type: ignore[arg-type]
    return _plain(accounting)


def _run_device(config: object, model: object) -> object:
    """Return the device the run actually trained on, for the hardware record (docs/03 §11.3).

    ``resolve_device("auto")`` answers a different question -- "what WOULD this machine pick?" --
    so using it here records a device the run never used whenever ``training.device`` was explicit
    (a CPU run on a Mac with MPS available gets labelled ``mps``). docs/03 §11.3 records hardware
    precisely because bit-level reproduction is hardware-dependent, so a wrong device string
    invalidates the audit trail rather than merely cosmeticising it.

    Precedence is: the live parameter device (the truth after ``Module.to``), then the resolved
    ``training.device``, then ``"auto"``.

    Args:
        config: The resolved :class:`RunConfig`, or a placeholder when unavailable.
        model: The trained model, or an empty mapping when unavailable.

    Returns:
        A :class:`torch.device` suitable for :func:`describe_hardware`.
    """
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        try:
            first = next(iter(parameters()), None)
        except TypeError:  # pragma: no cover - defensive: a non-iterable parameter stream
            first = None
        if first is not None:
            return first.device
    spec = getattr(getattr(config, "training", None), "device", None)
    return resolve_device(str(spec)) if spec else resolve_device("auto")


def build_manifest(
    config: object,
    *,
    run_id: str,
    variant: str,
    seed: int,
    dataset_hash: Optional[str] = None,
    tokenizer_hash: Optional[str] = None,
    final_metrics: Optional[Dict[str, object]] = None,
    model: Optional[object] = None,
) -> Dict[str, object]:
    """Assemble the machine-readable run manifest (docs/03 §11.4).

    Args:
        config: The resolved :class:`RunConfig`.
        run_id: Unique run identifier.
        variant: ``"A"``, ``"B"``, or ``"C"``.
        seed: The run seed.
        dataset_hash: Dataset artifact hash.
        tokenizer_hash: Tokenizer artifact hash.
        final_metrics: Metrics up to the final logged step.
        model: The trained model, when available. Its controller is queried so the manifest records
            ``tau``, ``hard``, the per-expert selection, the lambdas, the budget reading, the router
            widths and BOTH cost conventions -- the learned precision decision is otherwise unqualified
            by the resolved config alone, and the bit-count claims in docs/04 §9.3 must be auditable
            from the manifest without reloading weights. The same object feeds
            ``parameter_accounting``, which reports resident vs per-token-active parameters and the
            dual-convention bit budget from :mod:`momqge.utils.params`; with no model the accounting
            falls back to the uniform step-0 distribution and says so.

    Returns:
        A JSON-serializable manifest dictionary.
    """
    return {
        "run_id": run_id,
        "variant": variant,
        "seed": int(seed),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "hardware": describe_hardware(_run_device(config, model if model is not None else {})),
        "library_versions": _library_versions(),
        "tokenizer_hash": tokenizer_hash,
        "dataset_hash": dataset_hash,
        "resolved_config": getattr(config, "to_dict", lambda: {})(),  # type: ignore[operator]
        "precision": _plain(_precision_state(model if model is not None else {}, config)),
        "parameter_accounting": _parameter_accounting(
            model if model is not None else {}, config
        ),
        "final_metrics": final_metrics or {},
    }


def write_manifest(path: str | Path, manifest: Dict[str, object]) -> Path:
    """Write a run manifest as canonical JSON (docs/03 §11.4).

    Args:
        path: Destination ``.json``.
        manifest: The manifest produced by :func:`build_manifest`.

    Returns:
        The path written.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, sort_keys=True, indent=2, default=str), encoding="utf-8")
    return target


def _torch():  # type: ignore[no-untyped-def]
    """Import :mod:`torch` lazily so this module stays importable without torch."""
    import torch

    return torch


def _plain(obj: object) -> object:
    """Round-trip a metadata structure through JSON to force plain Python primitives.

    Args:
        obj: A dict/list of metadata; may contain str subclasses (e.g. ``TorchVersion``) or
            other types that ``torch.load(weights_only=True)`` refuses to unpickle.

    Returns:
        An equivalent structure of only ``dict``/``list``/``str``/``int``/``float``/``bool``/
        ``None`` values.
    """
    return json.loads(json.dumps(obj, default=str))
