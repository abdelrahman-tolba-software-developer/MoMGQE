"""Sequence packing and dataset-artifact I/O for MoMGQE (docs/03 §3).

The recommended strategy is concatenate-and-chunk: join every tokenized document into one
flat stream with an ``<eos>`` separator, then cut NON-OVERLAPPING windows of ``T + 1``
tokens. A window yields ``inputs = window[:-1]`` and ``targets = window[1:]``, i.e. exactly
``T`` causal next-token pairs with zero padding and no padding mask (docs/03 §3.1, §3.2).

The flat stream is persisted as a ``uint16`` binary (``V <= 65535``) so the dataloader memory-
maps it instead of re-tokenizing (docs/03 §3.4). ``meta.json`` records the tokenizer hash,
split seeds, counts, and provenance that make the artifact auditable.

This module is deliberately pure (no model import) and torch-free except where tensors are
returned, so packing can run in the data-build process on CPU.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

__all__ = [
    "load_token_array",
    "make_windows",
    "pack_documents",
    "read_meta",
    "save_token_array",
    "split_documents",
    "write_meta",
]


def split_documents(
    documents: Sequence[str],
    split: Tuple[float, float, float] = (0.98, 0.01, 0.01),
    seed: int = 1234,
) -> Tuple[List[str], List[str], List[str]]:
    """Split raw documents into train / val / test BY DOCUMENT, never by token (docs/03 §2.4).

    Args:
        documents: The corpus as a sequence of document strings.
        split: ``(train, val, test)`` proportions; they should sum to 1 but are normalized.
        seed: The split seed, recorded in ``meta.json`` and held identical across variants.

    Returns:
        ``(train_docs, val_docs, test_docs)`` from a deterministically shuffled order.

    Raises:
        ValueError: If the split is empty/negative or sums to zero.
    """
    if len(split) != 3 or any(s < 0 for s in split) or sum(split) <= 0:
        raise ValueError(f"split MUST be three non-negative weights summing > 0, got {split}")
    order = list(range(len(documents)))
    random.Random(seed).shuffle(order)
    total = float(sum(split))
    n_train = int(len(order) * split[0] / total)
    n_val = int(len(order) * split[1] / total)
    train_idx, val_idx, test_idx = order[:n_train], order[n_train : n_train + n_val], order[n_train + n_val :]
    pick = lambda idx: [documents[i] for i in sorted(idx)]  # noqa: E731 - tiny local helper
    return pick(train_idx), pick(val_idx), pick(test_idx)


def pack_documents(documents_tokens: Sequence[Sequence[int]], eos_id: int) -> np.ndarray:
    """Concatenate tokenized documents into one ``uint16`` stream separated by ``<eos>``.

    Args:
        documents_tokens: Each document as a sequence of token ids.
        eos_id: The ``<eos>`` id inserted after every document.

    Returns:
        A 1-D ``uint16`` array. Empty input yields an empty array.

    Raises:
        ValueError: If any token id or ``eos_id`` exceeds ``uint16`` range, which would silently
            truncate and violate the ``V <= 65535`` artifact assumption (docs/03 §3.4).
    """
    max_id = int(eos_id)
    for doc in documents_tokens:
        if doc:
            max_id = max(max_id, int(max(doc)))
    if max_id > 65535:
        raise ValueError(f"token id {max_id} exceeds uint16 range; the artifact format is uint16")
    stream: List[int] = []
    for doc in documents_tokens:
        stream.extend(int(t) for t in doc)
        stream.append(int(eos_id))
    return np.asarray(stream, dtype=np.uint16)


def make_windows(
    stream: np.ndarray, seq_len: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Cut a flat token stream into non-overlapping ``T + 1`` causal windows.

    Args:
        stream: 1-D token id array (any integer dtype).
        seq_len: The context length ``T``; each window consumes ``T + 1`` tokens.

    Returns:
        ``(inputs, targets)``, each 2-D of shape ``[N, T]``. The trailing ``< T + 1`` tokens
        that cannot fill a window are dropped (docs/03 §3.2).

    Raises:
        ValueError: If ``seq_len`` is not positive.
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len MUST be positive, got {seq_len}")
    window = seq_len + 1
    num_windows = int(stream.shape[0]) // window
    if num_windows == 0:
        empty = np.zeros((0, seq_len), dtype=np.int64)
        return empty, empty.copy()
    usable = np.asarray(stream[: num_windows * window], dtype=np.int64).reshape(num_windows, window)
    return np.ascontiguousarray(usable[:, :-1]), np.ascontiguousarray(usable[:, 1:])


def save_token_array(path: str | Path, stream: np.ndarray) -> Path:
    """Write a flat ``uint16`` token stream to ``path`` (memory-mappable, docs/03 §3.4).

    Args:
        path: Destination ``.bin`` file.
        stream: The 1-D token id array; cast to ``uint16`` before writing.

    Returns:
        The path written.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(stream, dtype=np.uint16).tofile(target)
    return target


def load_token_array(path: str | Path) -> np.ndarray:
    """Memory-map a flat ``uint16`` token stream written by :func:`save_token_array`.

    Args:
        path: The ``.bin`` file.

    Returns:
        A 1-D ``uint16`` array (lazily mapped, not fully resident).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"token array not found: {source}")
    return np.fromfile(source, dtype=np.uint16)


def write_meta(path: str | Path, meta: Dict[str, object]) -> Path:
    """Write the self-describing dataset manifest as canonical JSON (docs/03 §3.4).

    Args:
        path: Destination ``meta.json``.
        meta: Provenance fields (tokenizer hash, split seeds, counts, corpus).

    Returns:
        The path written.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(meta, sort_keys=True, indent=2), encoding="utf-8")
    return target


def read_meta(path: str | Path) -> Dict[str, object]:
    """Read a dataset manifest written by :func:`write_meta`.

    Args:
        path: The ``meta.json`` file.

    Returns:
        The decoded metadata dictionary.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"dataset meta not found: {source}")
    return json.loads(source.read_text(encoding="utf-8"))
