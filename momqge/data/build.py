"""Build packed dataset artifacts from a raw text corpus (docs/03 §2-§3).

The pipeline is: discover documents -> split BY DOCUMENT -> (optionally train a) tokenizer ->
encode each split -> pack into a flat ``uint16`` stream -> write ``train/val/test`` bins and a
self-describing ``meta.json``. After this runs, :class:`momqge.data.dataset.PackedDataset`
memory-maps the bins and the trainer never touches raw text again.

Document discovery reads ``*.txt`` files under ``raw_dir`` (recursively). ``separator`` splits a
file into documents: the default blank-line split suits paragraph corpora (WikiText-style); pass
``separator="\\n"`` for one-doc-per-line corpora (TinyStories-style).

Tokenizer choice follows the environment: the reference SentencePiece BPE path when
``sentencepiece`` is installed and the target ends in ``.model`` (docs/02 §13), otherwise the
pure-Python byte-level BPE fallback so the pipeline still runs end-to-end.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

from momqge.config.schema import RunConfig
from momqge.data.packing import pack_documents, save_token_array, split_documents, write_meta
from momqge.data.tokenizer import (
    ByteLevelBPETokenizer,
    SentencePieceTokenizer,
    Tokenizer,
    load_tokenizer,
    sentencepiece_available,
)
from momqge.utils.logging import get_logger

__all__ = ["build_dataset", "discover_documents", "iter_tokenized"]

_LOGGER = get_logger(__name__)

_DEFAULT_SEPARATOR = r"\n\s*\n"


def discover_documents(
    raw_dir: str | Path,
    *,
    separator: str = _DEFAULT_SEPARATOR,
    pattern: str = "*.txt",
    min_chars: int = 1,
    max_files: Optional[int] = None,
) -> Iterator[str]:
    """Yield documents from every matching text file under ``raw_dir``.

    Args:
        raw_dir: Directory to scan recursively.
        separator: Regex used to split a file into documents (blank lines by default).
        pattern: Glob selecting files, e.g. ``"*.txt"``.
        min_chars: Documents shorter than this (after strip) are dropped.
        max_files: Optional cap on the number of files read.

    Yields:
        Non-empty document strings, in file order.

    Raises:
        FileNotFoundError: If ``raw_dir`` does not exist.
    """
    root = Path(raw_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"raw corpus directory not found: {root}")
    regex = re.compile(separator)
    files = sorted(root.rglob(pattern))
    if max_files is not None:
        files = files[:max_files]
    for file_path in files:
        text = file_path.read_text(encoding="utf-8", errors="replace")
        for chunk in regex.split(text):
            doc = chunk.strip()
            if len(doc) >= min_chars:
                yield doc


def iter_tokenized(tokenizer: Tokenizer, documents: Sequence[str]) -> List[List[int]]:
    """Encode every document, skipping the reserved ids (docs/03 §3.1).

    Args:
        tokenizer: The loaded tokenizer.
        documents: The document strings to encode.

    Returns:
        A list of token-id lists, one per document.
    """
    return [tokenizer.encode(doc) for doc in documents]


def _train_tokenizer(
    train_docs: Sequence[str], tokenizer_path: Path, vocab_size: int
) -> Tokenizer:
    """Train a tokenizer on the TRAIN split only, then load it back.

    Training on the train split (not the whole corpus) avoids leaking val/test vocabulary.

    Args:
        train_docs: Training documents.
        tokenizer_path: Destination artifact path. ``.model`` selects SentencePiece,
            anything else the byte-level BPE fallback.
        vocab_size: Target ``V``.

    Returns:
        The freshly trained tokenizer.
    """
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    if sentencepiece_available() and tokenizer_path.suffix == ".model":
        prefix = str(tokenizer_path.with_suffix(""))
        corpus_file = tokenizer_path.with_suffix(".train.txt")
        corpus_file.write_text("\n\n".join(train_docs), encoding="utf-8")
        _LOGGER.info("training SentencePiece BPE on %d docs -> %s", len(train_docs), prefix)
        return SentencePieceTokenizer.train([corpus_file], prefix, vocab_size=vocab_size)
    json_path = tokenizer_path.with_suffix(".json")
    _LOGGER.info("training byte-level BPE fallback on %d docs -> %s", len(train_docs), json_path)
    return ByteLevelBPETokenizer.train(documents=list(train_docs), model_prefix=json_path, vocab_size=vocab_size)


def build_dataset(
    cfg: RunConfig,
    *,
    raw_dir: Optional[str] = None,
    tokenizer_path: Optional[str] = None,
    train_tokenizer: bool = False,
    vocab_size: Optional[int] = None,
    separator: str = _DEFAULT_SEPARATOR,
    min_chars: int = 1,
    max_files: Optional[int] = None,
) -> Dict[str, object]:
    """Turn a raw corpus into the packed artifacts named by ``cfg.data``.

    Args:
        cfg: The resolved run config; ``cfg.data`` supplies paths, split, and seed.
        raw_dir: Override for ``data.raw_corpus_path``.
        tokenizer_path: Override for ``data.tokenizer_path``.
        train_tokenizer: When ``True`` (re)train the tokenizer on the train split; when
            ``False`` an existing artifact is loaded.
        vocab_size: Target ``V`` for tokenizer training; defaults to ``model.vocab_size``.
        separator: Document-splitting regex passed to :func:`discover_documents`.
        min_chars: Minimum document length kept.
        max_files: Optional cap on corpus files (useful for smoke runs).

    Returns:
        The ``meta.json`` dictionary that was written (also usable to align ``cfg.model``).

    Raises:
        ValueError: If no documents are discovered, or the tokenizer vocabulary exceeds
            ``uint16`` (65535) which the artifact format requires.
    """
    data = cfg.data
    source = Path(raw_dir or data.raw_corpus_path)
    tok_path = Path(tokenizer_path or data.tokenizer_path)

    documents = list(discover_documents(source, separator=separator, min_chars=min_chars, max_files=max_files))
    if not documents:
        raise ValueError(f"no documents found under {source} (separator={separator!r})")
    _LOGGER.info("discovered %d documents under %s", len(documents), source)

    train_docs, val_docs, test_docs = split_documents(documents, tuple(data.split), data.split_seed)

    if train_tokenizer or not _artifact_exists(tok_path):
        target_vocab = int(vocab_size or cfg.model.vocab_size)
        tokenizer = _train_tokenizer(train_docs, tok_path, target_vocab)
    else:
        tokenizer = load_tokenizer(tok_path)

    if tokenizer.vocab_size > 65535:
        raise ValueError(
            f"tokenizer V={tokenizer.vocab_size} exceeds the uint16 artifact range (65535)"
        )

    eos_id = tokenizer.eos_id
    splits = {
        "train": pack_documents(iter_tokenized(tokenizer, train_docs), eos_id),
        "val": pack_documents(iter_tokenized(tokenizer, val_docs), eos_id),
        "test": pack_documents(iter_tokenized(tokenizer, test_docs), eos_id),
    }
    save_token_array(data.train_tokens_path, splits["train"])
    save_token_array(data.val_tokens_path, splits["val"])
    save_token_array(data.test_tokens_path, splits["test"])

    meta: Dict[str, object] = {
        "corpus": data.corpus,
        "tokenizer_path": str(tok_path),
        "tokenizer_backend": getattr(tokenizer, "backend", "byte_level_bpe"),
        "tokenizer_hash": tokenizer.artifact_hash,
        "vocab_size": int(tokenizer.vocab_size),
        "split": list(data.split),
        "split_seed": int(data.split_seed),
        "num_documents": {"train": len(train_docs), "val": len(val_docs), "test": len(test_docs)},
        "num_tokens": {name: int(arr.shape[0]) for name, arr in splits.items()},
        "exact_task_ratio": float(data.exact_task_ratio),
        "packing": "eos-joined stream, non-overlapping T+1 windows (docs/03 section 3)",
    }
    write_meta(data.meta_path, meta)
    _LOGGER.info(
        "wrote artifacts: train=%d val=%d test=%d tokens (V=%d) to %s",
        int(splits["train"].shape[0]),
        int(splits["val"].shape[0]),
        int(splits["test"].shape[0]),
        int(tokenizer.vocab_size),
        str(Path(data.train_tokens_path).parent),
    )
    return meta


def _artifact_exists(tokenizer_path: Path) -> bool:
    """Return whether a loadable tokenizer artifact already exists at ``tokenizer_path``.

    Args:
        tokenizer_path: The configured tokenizer path.

    Returns:
        ``True`` when the file, a ``.model``, or a ``.json`` sidecar exists.
    """
    return any(
        candidate.is_file()
        for candidate in (tokenizer_path, tokenizer_path.with_suffix(".model"), tokenizer_path.with_suffix(".json"))
    )
