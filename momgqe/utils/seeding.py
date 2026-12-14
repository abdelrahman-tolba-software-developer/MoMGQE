"""Deterministic seeding helpers for MoMGQE.

docs/03 §11.2 requires the seeds of *every* RNG (python, numpy, framework, cuda) in the
checkpoint manifest, and docs/03 §4.4 requires the batch sampler to be seeded from
``(run_seed, epoch)`` so that a run is resumable and so that variants A, B, and C see
the same data order for the same seed.

Reproducibility limits MUST be stated honestly (docs/03 §11.3): same seed + same
hardware + same library versions is usually bit-identical, but the same seed on a
*different GPU* is NOT, because reduction ordering differs and floating-point addition is
not associative. Multi-seed reporting is the correct target, not bit-exact cross-hardware
reproduction.
"""

from __future__ import annotations

import os
import random

import torch

try:  # NumPy is a declared dependency, but seeding must degrade gracefully.
    import numpy as np
except ImportError:  # pragma: no cover - exercised only in minimal environments
    np = None  # type: ignore[assignment]

__all__ = ["make_generator", "sampler_seed", "seed_everything"]

_MASK64 = (1 << 64) - 1
# SplitMix64 constants; a fixed integer mix keeps sampler_seed stable across processes,
# platforms, and library versions (unlike the salted builtin hash()).
_GOLDEN_GAMMA = 0x9E3779B97F4A7C15
_EPOCH_GAMMA = 0xC2B2AE3D27D4EB4F
_SEED_OFFSET = 0x165667B19E3779F9
_MIX_A = 0xBF58476D1CE4E5B9
_MIX_B = 0x94D049BB133111EB
_MAX_TORCH_SEED = 1 << 63


def _mps_available() -> bool:
    """Return whether the MPS backend is usable.

    Returns:
        ``True`` when this build of torch exposes an available MPS backend.
    """
    backend = getattr(torch.backends, "mps", None)
    return backend is not None and bool(backend.is_available())


def seed_everything(seed: int, deterministic: bool = False) -> dict[str, int]:
    """Seed every RNG the reference implementation uses.

    Seeds Python's :mod:`random`, NumPy (when importable), torch CPU, torch CUDA (when
    available) and torch MPS (when available). ``PYTHONHASHSEED`` is also recorded, but
    it only takes effect at interpreter start-up, so it influences child processes spawned
    after this call rather than the already-running interpreter.

    Args:
        seed: The run seed. Must be a non-negative integer.
        deterministic: When ``True``, also enable deterministic torch algorithms and
            cuDNN determinism.

    Returns:
        The seeds actually applied, keyed by RNG name, for the run manifest.

    Raises:
        ValueError: If ``seed`` is negative.
    """
    if seed < 0:
        raise ValueError(f"seed MUST be >= 0, got {seed}")

    applied: dict[str, int] = {"python": seed, "torch": seed}

    random.seed(seed)
    torch.manual_seed(seed)

    if np is not None:
        np.random.seed(seed)
        applied["numpy"] = seed

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        applied["torch_cuda"] = seed

    if _mps_available():
        manual_seed = getattr(getattr(torch, "mps", None), "manual_seed", None)
        if callable(manual_seed):
            manual_seed(seed)
            applied["torch_mps"] = seed

    os.environ["PYTHONHASHSEED"] = str(seed)
    applied["python_hash_seed"] = seed

    if deterministic:
        torch.use_deterministic_algorithms(True)
        cudnn = getattr(torch.backends, "cudnn", None)
        if cudnn is not None:
            cudnn.deterministic = True
            cudnn.benchmark = False
        applied["deterministic_algorithms"] = 1

    return applied


def make_generator(seed: int, device: str = "cpu") -> torch.Generator:
    """Return a torch generator seeded with ``seed`` on ``device``.

    Args:
        seed: The generator seed.
        device: The device the generator will produce random numbers on.

    Returns:
        A seeded :class:`torch.Generator`.
    """
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def sampler_seed(run_seed: int, epoch: int) -> int:
    """Derive the batch-sampler seed for one epoch.

    docs/03 §4.4 requires the sampler RNG to be seeded from ``(run_seed, epoch)`` so that
    each epoch shuffles differently, the order is identical across variants A/B/C for a
    given run seed, and a resumed run reproduces the remaining order exactly.

    The derivation is pure integer arithmetic (a SplitMix64 finalizer over a linear
    combination of the two inputs), so it is stable across processes, machines, and
    library versions.

    Args:
        run_seed: The run-level seed.
        epoch: The zero-based epoch index.

    Returns:
        A non-negative seed that fits in a signed 64-bit integer.

    Raises:
        ValueError: If ``run_seed`` or ``epoch`` is negative.
    """
    if run_seed < 0:
        raise ValueError(f"run_seed MUST be >= 0, got {run_seed}")
    if epoch < 0:
        raise ValueError(f"epoch MUST be >= 0, got {epoch}")

    state = (run_seed * _GOLDEN_GAMMA + epoch * _EPOCH_GAMMA + _SEED_OFFSET) & _MASK64
    state = ((state ^ (state >> 30)) * _MIX_A) & _MASK64
    state = ((state ^ (state >> 27)) * _MIX_B) & _MASK64
    state ^= state >> 31
    return state % _MAX_TORCH_SEED
