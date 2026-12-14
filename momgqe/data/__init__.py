"""Tokenization and data contracts for MoMGQE.

This package exposes the tokenizer contract of ``docs/02`` §13 and §14. The two backends
(:class:`~momgqe.data.tokenizer.SentencePieceTokenizer` and the pure-Python
:class:`~momgqe.data.tokenizer.ByteLevelBPETokenizer` fallback) satisfy the same
:class:`~momgqe.data.tokenizer.Tokenizer` protocol, so the model and the data pipeline are
written against the protocol rather than a concrete class.

The package deliberately imports only the tokenizer module, which has no ``torch``
dependency, so ``import momgqe.data`` stays cheap.
"""

from __future__ import annotations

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
    "SentencePieceTokenizer",
    "Tokenizer",
    "default_sentencepiece_train_args",
    "load_tokenizer",
    "sentencepiece_available",
]
