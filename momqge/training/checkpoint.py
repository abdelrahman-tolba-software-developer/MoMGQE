"""Checkpoint save/resume and the run manifest for MoMQGE (docs/03 §11).

A checkpoint MUST contain, per docs/03 §11.2:

* the LATENT FP32 master weights (``state_dict``) — NOT the quantized values, because the
  optimizer state refers to the latent weights and a quantized checkpoint cannot be resumed;
* the optimizer state (AdamW ``m``, ``v``, step count);
* the loss-scaler state (when FP16 dynamic scaling is active on CUDA);
* the schedule parameters and the current ``global_step`` (the warmup/cosine schedule is
  step-indexed, so restoring ``global_step`` resumes LR exactly);
* the FULL resolved config and run metadata (seeds, hardware, library versions, artifact hashes).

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
_CHECKPOINT_FORMAT_VERSION = 1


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
        ValueError: If the checkpoint format version is newer than this code understands.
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
    model = getattr(trainer, "model")
    model.load_state_dict(payload["model"])
    if restore_optimizer:
        getattr(trainer, "optimizer").load_state_dict(payload["optimizer"])
        scaler_state = payload.get("scaler")
        if scaler_state is not None and bool(getattr(trainer, "scaler_enabled", False)):
            getattr(trainer, "scaler").load_state_dict(scaler_state)
        trainer.global_step = int(payload.get("step", 0))  # type: ignore[attr-defined]
    _LOGGER.info("checkpoint restored: %s (resumed at step %d)", source, trainer.global_step)
    return int(trainer.global_step)  # type: ignore[no-any-return]


def build_manifest(
    config: object,
    *,
    run_id: str,
    variant: str,
    seed: int,
    dataset_hash: Optional[str] = None,
    tokenizer_hash: Optional[str] = None,
    final_metrics: Optional[Dict[str, object]] = None,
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

    Returns:
        A JSON-serializable manifest dictionary.
    """
    return {
        "run_id": run_id,
        "variant": variant,
        "seed": int(seed),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "hardware": describe_hardware(resolve_device("auto")),
        "library_versions": _library_versions(),
        "tokenizer_hash": tokenizer_hash,
        "dataset_hash": dataset_hash,
        "resolved_config": getattr(config, "to_dict", lambda: {})(),  # type: ignore[operator]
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
