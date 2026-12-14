"""Shared utilities for MoMGQE.

Submodules are re-exported lazily (PEP 562) so that ``import momgqe.utils`` stays cheap
and does not pull in :mod:`torch` until a torch-dependent helper is actually used. This
also keeps ``momgqe.config`` importable from ``momgqe.utils.params`` without an import
cycle: :mod:`momgqe.config.schema` imports the logger from this package.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "JsonlMetricWriter",
    "active_parameters_per_token",
    "autocast_context",
    "bit_budget",
    "count_parameters",
    "describe_hardware",
    "get_logger",
    "make_generator",
    "parameter_breakdown",
    "peak_memory_bytes",
    "reset_peak_memory",
    "resolve_device",
    "sampler_seed",
    "seed_everything",
    "setup_logging",
]

_EXPORTS: dict[str, str] = {
    "JsonlMetricWriter": "momgqe.utils.logging",
    "get_logger": "momgqe.utils.logging",
    "setup_logging": "momgqe.utils.logging",
    "make_generator": "momgqe.utils.seeding",
    "sampler_seed": "momgqe.utils.seeding",
    "seed_everything": "momgqe.utils.seeding",
    "autocast_context": "momgqe.utils.device",
    "describe_hardware": "momgqe.utils.device",
    "peak_memory_bytes": "momgqe.utils.device",
    "reset_peak_memory": "momgqe.utils.device",
    "resolve_device": "momgqe.utils.device",
    "active_parameters_per_token": "momgqe.utils.params",
    "bit_budget": "momgqe.utils.params",
    "count_parameters": "momgqe.utils.params",
    "parameter_breakdown": "momgqe.utils.params",
}


def __getattr__(name: str) -> Any:
    """Import and return a lazily re-exported utility (PEP 562).

    Args:
        name: The attribute being looked up on this package.

    Returns:
        The requested utility object, cached in the module namespace afterwards.

    Raises:
        AttributeError: If ``name`` is not a re-exported utility.
    """
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the public names of this package.

    Returns:
        The sorted re-exported names.
    """
    return sorted(__all__)
