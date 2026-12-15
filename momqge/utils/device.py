"""Device selection, autocast policy, and memory instrumentation for MoMQGE.

The reference design trains in FP16 with dynamic loss scaling (docs/04 §4), so the two
places where a device assumption silently corrupts numerics are guarded here:

* :func:`autocast_context` refuses to build a CPU autocast context, because CPU autocast
  to fp16 is unsupported and would silently produce wrong numerics;
* :func:`peak_memory_bytes` reports the accounting quantity docs/08 §7.1 asks for, or
  ``None`` when the backend exposes no allocator statistics.
"""

from __future__ import annotations

import os
import platform
from contextlib import nullcontext
from typing import Any, ContextManager  # noqa: UP035 - contract-specified spelling

import torch

__all__ = [
    "autocast_context",
    "describe_hardware",
    "peak_memory_bytes",
    "reset_peak_memory",
    "resolve_device",
]

_AUTOCAST_DTYPES: dict[str, torch.dtype] = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


def _mps_available() -> bool:
    """Return whether the MPS backend is usable.

    Returns:
        ``True`` when this build of torch exposes an available MPS backend.
    """
    backend = getattr(torch.backends, "mps", None)
    return backend is not None and bool(backend.is_available())


def resolve_device(spec: str = "auto") -> torch.device:
    """Resolve a device specification to a concrete :class:`torch.device`.

    ``"auto"`` prefers CUDA, then MPS, then CPU. An explicit specification is validated:
    requesting an unavailable accelerator raises instead of silently falling back, because
    a silent fallback would make a GPU run look like it completed.

    Args:
        spec: ``"auto"``, or any torch device string such as ``"cpu"``, ``"cuda"``,
            ``"cuda:0"``, ``"mps"``.

    Returns:
        The resolved device.

    Raises:
        ValueError: If an explicitly requested accelerator is unavailable.
    """
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _mps_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(spec)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"device '{spec}' requested but torch.cuda.is_available() is False")
    if device.type == "mps" and not _mps_available():
        raise ValueError(f"device '{spec}' requested but the MPS backend is unavailable")
    return device


def describe_hardware(device: torch.device) -> dict[str, Any]:
    """Describe the hardware behind ``device`` for the run manifest.

    docs/03 §11.2 requires a hardware description in every checkpoint, and docs/03 §11.3
    requires that hardware be recorded because cross-hardware bit-exact reproduction is
    not achievable.

    Args:
        device: The device to describe.

    Returns:
        A JSON-serialisable description of the device and host.
    """
    info: dict[str, Any] = {
        "device": str(device),
        "device_type": device.type,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": _mps_available(),
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "device_name": None,
        "compute_capability": None,
        "total_memory_bytes": None,
    }

    if device.type == "cuda" and torch.cuda.is_available():
        index = device.index if device.index is not None else torch.cuda.current_device()
        info["device_name"] = torch.cuda.get_device_name(index)
        info["compute_capability"] = list(torch.cuda.get_device_capability(index))
        info["total_memory_bytes"] = int(torch.cuda.get_device_properties(index).total_memory)
    elif device.type == "mps":
        recommended = getattr(getattr(torch, "mps", None), "recommended_max_memory", None)
        if callable(recommended):
            info["total_memory_bytes"] = int(recommended())
        info["device_name"] = "Apple GPU (MPS)"

    return info


def autocast_context(device: torch.device, dtype_name: str) -> ContextManager[None]:
    """Return the autocast context for ``device`` and ``dtype_name``.

    CPU MUST get :func:`contextlib.nullcontext`: torch does not support CPU autocast to
    fp16, and asking for it either errors or silently runs the model in a dtype that
    produces wrong numerics. ``fp32`` also yields a null context, because autocasting to
    full precision is a no-op that only invites warnings.

    Args:
        device: The device the forward pass runs on.
        dtype_name: One of ``"fp16"``, ``"bf16"``, ``"fp32"``.

    Returns:
        A context manager to wrap the forward pass in.

    Raises:
        ValueError: If ``dtype_name`` is not a supported autocast dtype name.
    """
    if dtype_name not in _AUTOCAST_DTYPES:
        raise ValueError(
            f"dtype_name MUST be one of {sorted(_AUTOCAST_DTYPES)}, got {dtype_name!r}"
        )
    if device.type == "cpu" or dtype_name == "fp32":
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=_AUTOCAST_DTYPES[dtype_name])


def peak_memory_bytes(device: torch.device) -> int | None:
    """Return the peak allocator usage for ``device``, if the backend exposes it.

    docs/08 §7.1 accepts ``torch.cuda.max_memory_allocated`` or process RSS as the
    measurement for "QAT resident bytes". CUDA reports the allocator peak; MPS exposes
    only a *current* allocation figure, which is reported here and MUST be labelled as
    current rather than peak in any report. Fake-quantization training keeps FP32 latent
    weights and optimizer states resident, so this number is expected to exceed the
    serialized packed size (docs/04 §9.4).

    Args:
        device: The device to query.

    Returns:
        Peak allocated bytes on CUDA, current allocated bytes on MPS, or ``None`` when no
        allocator statistics are available (CPU).
    """
    if device.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated(device))
    if device.type == "mps":
        current = getattr(getattr(torch, "mps", None), "current_allocated_memory", None)
        if callable(current):
            return int(current())
    return None


def reset_peak_memory(device: torch.device) -> None:
    """Reset the allocator peak statistics for ``device``.

    Call this at the start of a measured region so that the next
    :func:`peak_memory_bytes` call reflects that region only. Backends without peak
    statistics (CPU) are left untouched.

    Args:
        device: The device whose statistics should be reset.
    """
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
        return
    if device.type == "mps":
        reset = getattr(getattr(torch, "mps", None), "reset_peak_memory_stats", None)
        if callable(reset):
            reset()
