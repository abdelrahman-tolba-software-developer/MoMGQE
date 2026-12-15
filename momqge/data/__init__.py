"""Tokenization, packing, and dataset contracts for MoMGQE.

This package exposes the tokenizer contract of ``docs/02`` §13-§14 and the packing/dataset
contract of ``docs/03`` §3-§4. The two tokenizer backends
(:class:`~momgqe.data.tokenizer.SentencePieceTokenizer` and the pure-Python
:class:`~momgqe.data.tokenizer.ByteLevelBPETokenizer` fallback) satisfy the same
:class:`~momgqe.data.tokenizer.Tokenizer` protocol, so the model and the data pipeline are
written against the protocol rather than a concrete class.

``packing`` and ``build`` are torch-free (numpy/stdlib only), so they import eagerly.
:class:`~momgqe.data.dataset.PackedDataset` pulls in ``torch`` and is therefore re-exported
LAZILY via PEP 562 ``__getattr__``: ``import momgqe.data`` stays cheap until you actually use
the torch-backed dataset.
"""

from __future__ import annotations

from typing import Any

from momgqe.data.build import build_dataset, discover_documents, iter_tokenized
from momgqe.data.packing import (
    load_token_array,
    make_windows,
    pack_documents,
    read_meta,
    save_token_array,
    split_documents,
    write_meta,
)
from momgqe.data.tokenizer import (
    BOS_TOKEN,
    DIGIT_CHARS,
    EOS_TOKEN,
    PAD_TOKEN,
    ByteLevelBPETokenizer,
    SentencePieceTokenizer,
    Tokenizer,
    default_sentencepiece_train_args,
    load_tokenizer,
    sentencepiece_available,
)

__all__ = [
    "BOS_TOKEN",
    "DIGIT_CHARS",
    "EOS_TOKEN",
    "PAD_TOKEN",
    "ByteLevelBPETokenizer",
    "PackedDataset",
    "SentencePieceTokenizer",
    "Tokenizer",
    "build_dataset",
    "default_sentencepiece_train_args",
    "discover_documents",
    "iter_tokenized",
    "load_token_array",
    "load_tokenizer",
    "make_windows",
    "pack_documents",
    "read_meta",
    "save_token_array",
    "sentencepiece_available",
    "split_documents",
    "write_meta",
]

_LAZY_TORCH = {"PackedDataset": "momgqe.data.dataset"}


def __getattr__(name: str) -> Any:
    """Lazily import torch-dependent symbols on first access (PEP 562).

    Args:
        name: The attribute name being resolved.

    Returns:
        The resolved symbol.

    Raises:
        AttributeError: If ``name`` is not a known export of this package.
    """
    module_path = _LAZY_TORCH.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(module_path)
    value = getattr(module, name)
    globals()[name] = value  # cache so subsequent access skips __getattr__
    return value
