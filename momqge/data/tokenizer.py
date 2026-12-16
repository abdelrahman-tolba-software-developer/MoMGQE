"""Tokenizers for MoMQGE (docs/02 §13).

Two interchangeable backends implement the same :class:`Tokenizer` contract:

* :class:`SentencePieceTokenizer` — the backend docs/02 §13 recommends: SentencePiece with
  ``--model_type=bpe`` over a 256-byte base alphabet, NFKC off, digits force-split, and
  ``<pad>`` / ``<bos>`` / ``<eos>`` plus the ten single-digit symbols reserved as
  user-defined symbols so that they MUST NOT be produced by a merge (docs/02 §14).
* :class:`ByteLevelBPETokenizer` — a pure-Python byte-level BPE trainer and encoder that
  satisfies the same contract when ``sentencepiece`` is not importable. It is a *fallback*,
  not a drop-in replacement for a production tokenizer: training is single-threaded pure
  Python and is intended for corpora small enough to iterate on quickly (a few thousand
  documents), which is what the pre-flight tests of docs/02 §13 need.

Both backends MUST satisfy the properties the experiment depends on:

* exact reversibility, ``decode(encode(s)) == s`` (pre-flight T1);
* every ASCII digit character maps to exactly one token id, and that id decodes back to
  that digit (pre-flight T2/T3) — docs/02 §6.1 shows a chunked number tokenizer makes RQ1
  unanswerable, so this is a MUST, not a preference;
* reserved ids for ``<pad>`` / ``<bos>`` / ``<eos>`` that ordinary text can never produce
  (docs/02 §14);
* no out-of-vocabulary symbols: the 256-byte base alphabet covers arbitrary Unicode and code
  (docs/02 §13). The SentencePiece backend still CARRIES an ``<unk>`` id, because its BPE
  trainer requires the symbol, but byte fallback makes it unreachable — see
  :func:`default_sentencepiece_train_args`;

No task-type markers exist in either backend: RQ2 asks whether the router can specialize
*without* explicit task labels, so a ``<arith>``-style marker would answer a weaker question
(docs/02 §11.2).

Normative language follows docs/README.md §4: MUST / MUST NOT are requirements of the
reference design, SHOULD is strongly recommended (a deviation MUST be recorded in the run
config and applied identically to variants A, B, and C), MAY is implementation freedom, and
HYPOTHESIS marks an unverified prediction.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import re
from collections import Counter
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

from momqge.utils.logging import get_logger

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

_LOGGER = get_logger(__name__)

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
SPECIAL_TOKENS: Tuple[str, str, str] = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN)
DIGIT_CHARS = "0123456789"
_DIGIT_SET = frozenset(DIGIT_CHARS)

# ------------------------------------------------------------------------------------------
# Fallback vocabulary layout.
#
# Ids 0..255 are the 256 raw byte tokens, so pre-flight T8 ("ids 0..255 are the byte tokens",
# docs/02 §13) holds literally for this backend. The reserved ids and the ten digit symbols
# follow, and every learned merge occupies the ids after them.
#
# SentencePiece uses a *different* layout (pad=0, bos=1, eos=2, digit symbols, then the
# ``<0xNN>`` byte pieces), so T8's "ids 0..255" clause MUST NOT be assumed for that backend:
# the byte ids are discovered from the artifact instead. See momqge.data.preflight.
# ------------------------------------------------------------------------------------------
BYTE_VOCAB_SIZE = 256
_PAD_ID = BYTE_VOCAB_SIZE
_BOS_ID = BYTE_VOCAB_SIZE + 1
_EOS_ID = BYTE_VOCAB_SIZE + 2
_FIRST_DIGIT_ID = BYTE_VOCAB_SIZE + 3
_FIRST_MERGE_ID = _FIRST_DIGIT_ID + len(DIGIT_CHARS)
_FALLBACK_FORMAT = "momqge.byte_bpe"
_FALLBACK_VERSION = 1

# Pre-tokenization. Every character of the input MUST be consumed by exactly one
# alternative, otherwise the round-trip test T1 would silently drop characters; the final
# ``[\s\S]`` alternative is the catch-all that guarantees that.
#
#   " ?[^\W\d_]+"        an optional single space followed by a run of letters
#   "[0-9]"              one ASCII digit, always alone: this is the digit force-split
#   " ?(?:[^\w\s]|_)+"   an optional single space followed by punctuation / symbols
#   "\s+"                a run of whitespace (tabs and newlines included)
#   "[\s\S]"             catch-all for anything the classes above do not name
#
# Only ASCII digits are force-split. A non-ASCII digit such as U+0663 is a multi-byte UTF-8
# sequence, and the contract reserves exactly ten digit ids, so a single token per non-ASCII
# digit is impossible; those characters fall back to the byte alphabet and remain
# reversible.
_PRETOKEN_RE = re.compile(
    r" ?[^\W\d_]+|[0-9]| ?(?:[^\w\s]|_)+|\s+|[\s\S]",
    re.UNICODE,
)

_ENCODE_CACHE_LIMIT = 1 << 18


def sentencepiece_available() -> bool:
    """Return whether the ``sentencepiece`` package can be imported.

    Returns:
        ``True`` when :class:`SentencePieceTokenizer` can be constructed, ``False`` when the
        pure-Python fallback MUST be used instead.
    """
    try:  # pragma: no cover - depends on the environment
        import sentencepiece  # noqa: F401
    except ImportError:
        return False
    return True


def _sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file's bytes.

    Args:
        path: File to hash.

    Returns:
        The lowercase hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_segments(text: str) -> Iterator[str]:
    """Yield the pre-tokenization segments of ``text``.

    The concatenation of the yielded segments MUST equal ``text`` exactly; this is what
    makes ``decode(encode(text)) == text`` hold (pre-flight T1).

    Args:
        text: The text to segment.

    Yields:
        Non-empty segments in input order.
    """
    for match in _PRETOKEN_RE.finditer(text):
        yield match.group(0)


def _pair_multiplicities(seq: Sequence[int]) -> Dict[Tuple[int, int], int]:
    """Return how often each adjacent symbol pair occurs inside one word.

    Args:
        seq: The current symbol sequence of one word.

    Returns:
        A mapping from adjacent pair to its multiplicity inside ``seq``.
    """
    counts: Dict[Tuple[int, int], int] = {}
    for index in range(len(seq) - 1):
        pair = (seq[index], seq[index + 1])
        counts[pair] = counts.get(pair, 0) + 1
    return counts


@runtime_checkable
class Tokenizer(Protocol):
    """The tokenizer contract the data pipeline and the model are written against.

    Implementations MUST NOT emit a reserved id (``<pad>`` / ``<bos>`` / ``<eos>``) when
    encoding ordinary text, MUST map every ASCII digit character to exactly one id, and
    MUST be exactly reversible (docs/02 §13, §14).
    """

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """Encode text into token ids.

        Args:
            text: The text to encode.
            add_bos: Whether to prepend the ``<bos>`` id.
            add_eos: Whether to append the ``<eos>`` id.

        Returns:
            The token ids, in order.
        """
        ...  # pragma: no cover - protocol declaration

    def decode(self, ids: Sequence[int]) -> str:
        """Decode token ids back into text.

        Args:
            ids: The token ids to decode.

        Returns:
            The decoded text. Reserved ids decode to their literal surface form
            (``"<pad>"``, ``"<bos>"``, ``"<eos>"``).
        """
        ...  # pragma: no cover - protocol declaration

    @property
    def vocab_size(self) -> int:
        """Return ``V``, the number of ids in the vocabulary."""
        ...  # pragma: no cover - protocol declaration

    @property
    def pad_id(self) -> int:
        """Return the id of ``<pad>``."""
        ...  # pragma: no cover - protocol declaration

    @property
    def bos_id(self) -> int:
        """Return the id of ``<bos>``."""
        ...  # pragma: no cover - protocol declaration

    @property
    def eos_id(self) -> int:
        """Return the id of ``<eos>``."""
        ...  # pragma: no cover - protocol declaration

    @property
    def digit_ids(self) -> List[int]:
        """Return the ten digit ids; ``digit_ids[i]`` is the id of ``str(i)``."""
        ...  # pragma: no cover - protocol declaration

    def is_digit_id(self, token_id: int) -> bool:
        """Return whether ``token_id`` is one of the ten single-digit ids.

        Args:
            token_id: The id to test.

        Returns:
            ``True`` for exactly the ten digit ids.
        """
        ...  # pragma: no cover - protocol declaration

    @property
    def artifact_hash(self) -> str:
        """Return the hex SHA-256 digest of the tokenizer model file."""
        ...  # pragma: no cover - protocol declaration


class ByteLevelBPETokenizer:
    """Pure-Python byte-level BPE tokenizer, used when ``sentencepiece`` is unavailable.

    The base alphabet is the 256 raw bytes, so there is no ``<unk>`` and no
    out-of-vocabulary symbol: any Unicode string or code fragment is representable
    (docs/02 §13). Digits are force-split at pre-tokenization and map to ten reserved ids,
    so a merge can never produce a multi-digit token (docs/02 §6.1). ``<pad>``, ``<bos>``
    and ``<eos>`` are reserved ids that ordinary text can never produce (docs/02 §14).

    Vocabulary layout::

        0 .. 255     the 256 byte tokens
        256          <pad>
        257          <bos>
        258          <eos>
        259 .. 268   the ten single-digit symbols "0".."9"
        269 ..       learned merges, in merge-rank order

    Note that the byte tokens for ``0x30``-``0x39`` remain in the vocabulary (T8 requires all
    256 byte tokens) but ``encode`` MUST NOT emit them: the digit force-split rule maps a
    digit character to its reserved digit id instead. The two ids decode to the same
    character.

    This backend exists so that the pre-flight tests of docs/02 §13 can actually run. It is
    single-threaded pure Python and its training loop is O(merges x affected words); it is
    intended for corpora of a few thousand documents, not for a full pretraining corpus.
    """

    def __init__(self, model_path: str | Path) -> None:
        """Load a tokenizer artifact written by :meth:`save` or :meth:`train`.

        Args:
            model_path: Path to the JSON model file.

        Raises:
            FileNotFoundError: If ``model_path`` does not exist.
            ValueError: If the artifact is malformed or violates the tokenizer contract.
        """
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"tokenizer model not found: {path}")
        self._model_path = path
        state = json.loads(path.read_text(encoding="utf-8"))
        self._load_state(state)
        self._artifact_hash = _sha256_file(path)
        self._verify_contract()

    # --------------------------------------------------------------------------------------
    # Construction
    # --------------------------------------------------------------------------------------

    @classmethod
    def train(
        cls,
        input_files: Optional[Sequence[str | Path]] = None,
        model_prefix: Optional[str | Path] = None,
        vocab_size: int = 8000,
        *,
        documents: Optional[Sequence[str]] = None,
        min_frequency: int = 2,
        hard_vocab_limit: bool = False,
        max_documents: Optional[int] = None,
        log_every: int = 2000,
    ) -> ByteLevelBPETokenizer:
        """Train a byte-level BPE model and write it to ``model_prefix + '.json'``.

        Args:
            input_files: UTF-8 text files; each file is one document. Ignored when
                ``documents`` is given.
            model_prefix: Destination prefix. The model is written to ``<prefix>.json``.
            vocab_size: Target ``V``. The base vocabulary (256 bytes + 3 reserved + 10
                digits) is included, so ``vocab_size - 269`` merges are learned.
            documents: In-memory documents to train on, as an alternative to
                ``input_files``.
            min_frequency: A pair is only merged while its weighted corpus frequency is at
                least this value.
            hard_vocab_limit: When ``True`` a corpus that cannot supply ``vocab_size`` tokens
                raises instead of silently producing a smaller vocabulary. Mirrors the
                SentencePiece flag of the same name.
            max_documents: Optional cap on the number of documents read.
            log_every: Emit a progress record every this many merges.

        Returns:
            The trained tokenizer, loaded from the file that was just written.

        Raises:
            ValueError: If neither ``input_files`` nor ``documents`` is supplied, if
                ``model_prefix`` is missing, if ``vocab_size`` is below the base
                vocabulary, or if ``hard_vocab_limit`` cannot be satisfied.
        """
        if model_prefix is None:
            raise ValueError("model_prefix MUST be provided so the trained model can be written")
        if documents is None and not input_files:
            raise ValueError("either input_files or documents MUST be supplied")
        if vocab_size < _FIRST_MERGE_ID:
            raise ValueError(
                f"vocab_size MUST be >= {_FIRST_MERGE_ID} (256 bytes + 3 reserved + 10 digits), "
                f"got {vocab_size}"
            )
        if min_frequency < 1:
            raise ValueError(f"min_frequency MUST be >= 1, got {min_frequency}")

        corpus: List[str] = []
        if documents is not None:
            corpus = list(documents)
        else:
            for file_path in input_files or ():
                corpus.append(Path(file_path).read_text(encoding="utf-8"))
        if max_documents is not None:
            corpus = corpus[:max_documents]
        if not corpus:
            raise ValueError("the tokenizer training corpus MUST NOT be empty")

        segment_counts: Counter[bytes] = Counter()
        num_bytes = 0
        for document in corpus:
            num_bytes += len(document.encode("utf-8"))
            for segment in _iter_segments(document):
                if len(segment) == 1 and segment in _DIGIT_SET:
                    continue  # digits are reserved symbols and never take part in a merge
                segment_counts[segment.encode("utf-8")] += 1

        keys = sorted(segment_counts)
        words: List[List[int]] = [list(key) for key in keys]
        freqs: List[int] = [segment_counts[key] for key in keys]

        pair_counts: Dict[Tuple[int, int], int] = {}
        pair_words: Dict[Tuple[int, int], set] = {}
        for word_index, seq in enumerate(words):
            weight = freqs[word_index]
            for pair, multiplicity in _pair_multiplicities(seq).items():
                pair_counts[pair] = pair_counts.get(pair, 0) + multiplicity * weight
                pair_words.setdefault(pair, set()).add(word_index)

        heap: List[Tuple[int, Tuple[int, int]]] = [
            (-count, pair) for pair, count in pair_counts.items()
        ]
        heapq.heapify(heap)

        merges: List[Tuple[int, int]] = []
        next_id = _FIRST_MERGE_ID
        _LOGGER.info(
            "training byte-level BPE: %d documents, %d bytes, %d unique segments, target V=%d",
            len(corpus),
            num_bytes,
            len(words),
            vocab_size,
        )
        while next_id < vocab_size:
            best_pair: Optional[Tuple[int, int]] = None
            best_count = 0
            while heap:
                neg_count, pair = heapq.heappop(heap)
                current = pair_counts.get(pair, 0)
                if current <= 0 or -neg_count != current:
                    continue  # stale entry: the pair's count changed after this push
                best_pair = pair
                best_count = current
                break
            if best_pair is None:
                break  # no mergeable pair is left
            if best_count < min_frequency:
                if hard_vocab_limit:
                    raise ValueError(
                        f"cannot reach vocab_size={vocab_size}: the best remaining pair has "
                        f"frequency {best_count} < min_frequency={min_frequency}. Pass "
                        "min_frequency=1 (or a larger corpus) when the vocabulary size is pinned."
                    )
                break

            left, right = best_pair
            new_id = next_id
            next_id += 1
            merges.append((left, right))
            affected = sorted(pair_words.pop(best_pair, ()))
            for word_index in affected:
                seq = words[word_index]
                weight = freqs[word_index]
                for pair, multiplicity in _pair_multiplicities(seq).items():
                    remaining = pair_counts.get(pair, 0) - multiplicity * weight
                    if remaining <= 0:
                        pair_counts.pop(pair, None)
                        holders = pair_words.get(pair)
                        if holders is not None:
                            holders.discard(word_index)
                            if not holders:
                                pair_words.pop(pair, None)
                    else:
                        pair_counts[pair] = remaining
                        heapq.heappush(heap, (-remaining, pair))

                merged: List[int] = []
                index = 0
                length = len(seq)
                while index < length:
                    if (
                        index + 1 < length
                        and seq[index] == left
                        and seq[index + 1] == right
                    ):
                        merged.append(new_id)
                        index += 2
                    else:
                        merged.append(seq[index])
                        index += 1
                words[word_index] = merged

                for pair, multiplicity in _pair_multiplicities(merged).items():
                    updated = pair_counts.get(pair, 0) + multiplicity * weight
                    pair_counts[pair] = updated
                    pair_words.setdefault(pair, set()).add(word_index)
                    heapq.heappush(heap, (-updated, pair))

            if log_every > 0 and len(merges) % log_every == 0:
                _LOGGER.debug("byte-level BPE: %d merges, V=%d", len(merges), next_id)

        final_vocab_size = _FIRST_MERGE_ID + len(merges)
        if final_vocab_size != vocab_size:
            _LOGGER.warning(
                "byte-level BPE stopped at V=%d instead of the requested %d: the corpus "
                "cannot supply more merges at min_frequency=%d",
                final_vocab_size,
                vocab_size,
                min_frequency,
            )

        state = {
            "format": _FALLBACK_FORMAT,
            "version": _FALLBACK_VERSION,
            "vocab_size": final_vocab_size,
            "pad_id": _PAD_ID,
            "bos_id": _BOS_ID,
            "eos_id": _EOS_ID,
            "digit_ids": [_FIRST_DIGIT_ID + i for i in range(len(DIGIT_CHARS))],
            "first_merge_id": _FIRST_MERGE_ID,
            "merges": [list(pair) for pair in merges],
            "train": {
                "min_frequency": min_frequency,
                "hard_vocab_limit": hard_vocab_limit,
                "num_documents": len(corpus),
                "num_bytes": num_bytes,
                "num_unique_segments": len(keys),
            },
        }
        target = Path(str(model_prefix))
        if target.suffix != ".json":
            target = Path(f"{target}.json")
        cls._write_state(state, target)
        _LOGGER.info(
            "wrote byte-level BPE model %s (V=%d, %d merges)", target, final_vocab_size, len(merges)
        )
        return cls(target)

    @staticmethod
    def _write_state(state: Dict[str, Any], path: Path) -> None:
        """Write a tokenizer state dictionary to ``path`` in canonical form.

        The serialized bytes are canonical (sorted keys, no whitespace), so the SHA-256 of
        the file is a stable function of the model content.

        Args:
            state: The model state.
            path: Destination file.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(state, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        path.write_bytes(payload.encode("utf-8"))

    def save(self, path: str | Path) -> Path:
        """Write this tokenizer to ``path``.

        Args:
            path: Destination JSON file.

        Returns:
            The path that was written.
        """
        target = Path(path)
        self._write_state(self._state, target)
        self._artifact_hash = _sha256_file(target)
        return target

    def _load_state(self, state: Dict[str, Any]) -> None:
        """Validate and adopt a model state dictionary.

        Args:
            state: The decoded JSON state.

        Raises:
            ValueError: If the state does not describe a byte-level BPE model of this
                version, or if its id layout violates the contract.
        """
        if state.get("format") != _FALLBACK_FORMAT:
            raise ValueError(f"not a byte-level BPE artifact: format={state.get('format')!r}")
        if state.get("version") != _FALLBACK_VERSION:
            raise ValueError(f"unsupported artifact version: {state.get('version')!r}")
        if state.get("pad_id") != _PAD_ID or state.get("bos_id") != _BOS_ID:
            raise ValueError("reserved ids MUST be pad=256, bos=257, eos=258 in this backend")
        if state.get("eos_id") != _EOS_ID:
            raise ValueError("reserved ids MUST be pad=256, bos=257, eos=258 in this backend")
        expected_digits = [_FIRST_DIGIT_ID + i for i in range(len(DIGIT_CHARS))]
        if state.get("digit_ids") != expected_digits:
            raise ValueError("digit ids MUST be the contiguous block starting at 259")

        self._state = state
        self._merges: List[Tuple[int, int]] = [(int(a), int(b)) for a, b in state["merges"]]
        self._vocab_size = int(state["vocab_size"])
        if self._vocab_size != _FIRST_MERGE_ID + len(self._merges):
            raise ValueError(
                f"vocab_size {self._vocab_size} is inconsistent with "
                f"{len(self._merges)} merges"
            )

        id_to_bytes: List[Optional[bytes]] = [bytes([value]) for value in range(BYTE_VOCAB_SIZE)]
        id_to_bytes.extend([None, None, None])
        id_to_bytes.extend(digit.encode("ascii") for digit in DIGIT_CHARS)
        ranks: Dict[Tuple[int, int], int] = {}
        merged_bytes: Dict[int, bytes] = {}
        for rank, (left, right) in enumerate(self._merges):
            new_id = _FIRST_MERGE_ID + rank
            if left >= new_id or right >= new_id:
                raise ValueError(f"merge {rank} references an id that does not exist yet")
            left_bytes = id_to_bytes[left]
            right_bytes = id_to_bytes[right]
            if left_bytes is None or right_bytes is None:
                raise ValueError(
                    f"merge {rank} would merge a reserved symbol; reserved ids MUST NOT be "
                    "produced by a merge (docs/02 §14)"
                )
            payload = left_bytes + right_bytes
            id_to_bytes.append(payload)
            merged_bytes[new_id] = payload
            ranks[(left, right)] = rank

        self._id_to_bytes = id_to_bytes
        self._ranks = ranks
        self._merge_targets = {
            pair: _FIRST_MERGE_ID + rank for pair, rank in ranks.items()
        }
        self._special_surface = {_PAD_ID: PAD_TOKEN, _BOS_ID: BOS_TOKEN, _EOS_ID: EOS_TOKEN}
        self._digit_ids = list(expected_digits)
        self._digit_id_set = frozenset(self._digit_ids)
        self._encode_cache: Dict[str, Tuple[int, ...]] = {}

    def _verify_contract(self) -> None:
        """Assert the tokenizer contract on the loaded artifact.

        Raises:
            ValueError: If a digit does not map to exactly one id, if a reserved id is
                produced by ordinary text, or if the byte alphabet is incomplete.
        """
        for index, digit in enumerate(DIGIT_CHARS):
            ids = self.encode(digit)
            if ids != [self._digit_ids[index]]:
                raise ValueError(
                    f"digit {digit!r} MUST encode to exactly one id "
                    f"({self._digit_ids[index]}), got {ids}"
                )
            if self.decode(ids) != digit:
                raise ValueError(f"digit id {self._digit_ids[index]} MUST decode back to {digit!r}")
        for reserved in (_PAD_ID, _BOS_ID, _EOS_ID):
            if reserved in self.encode("the quick brown fox 1234"):
                raise ValueError("a reserved id MUST NOT be produced by encoding ordinary text")
        for value in range(BYTE_VOCAB_SIZE):
            if self._id_to_bytes[value] != bytes([value]):
                raise ValueError(f"byte token {value} MUST be present in the base alphabet")

    # --------------------------------------------------------------------------------------
    # Tokenizer contract
    # --------------------------------------------------------------------------------------

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """Encode text into token ids.

        Digits are force-split: every ASCII digit character maps to exactly one id
        (docs/02 §6.2). Reserved ids are never produced by the text itself.

        Args:
            text: The text to encode.
            add_bos: Whether to prepend the ``<bos>`` id.
            add_eos: Whether to append the ``<eos>`` id.

        Returns:
            The token ids, in order.
        """
        ids: List[int] = []
        for segment in _iter_segments(text):
            if len(segment) == 1 and segment in _DIGIT_SET:
                ids.append(self._digit_ids[ord(segment) - ord("0")])
                continue
            ids.extend(self._encode_segment(segment))
        if add_bos:
            ids.insert(0, self._bos_id)
        if add_eos:
            ids.append(self._eos_id)
        return ids

    def _encode_segment(self, segment: str) -> List[int]:
        """Encode one non-digit pre-tokenization segment.

        Args:
            segment: A segment that does not consist of a single ASCII digit.

        Returns:
            The ids of the segment, applying every learned merge in rank order.
        """
        cached = self._encode_cache.get(segment)
        if cached is not None:
            return list(cached)
        seq = list(segment.encode("utf-8"))
        while len(seq) > 1:
            best_rank: Optional[int] = None
            best_index = -1
            for index in range(len(seq) - 1):
                rank = self._ranks.get((seq[index], seq[index + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_index = index
            if best_rank is None:
                break
            left = seq[best_index]
            right = seq[best_index + 1]
            target = self._merge_targets[(left, right)]
            merged: List[int] = []
            index = 0
            length = len(seq)
            while index < length:
                if index + 1 < length and seq[index] == left and seq[index + 1] == right:
                    merged.append(target)
                    index += 2
                else:
                    merged.append(seq[index])
                    index += 1
            seq = merged
        if len(self._encode_cache) >= _ENCODE_CACHE_LIMIT:
            self._encode_cache.clear()
        self._encode_cache[segment] = tuple(seq)
        return seq

    def decode(self, ids: Sequence[int]) -> str:
        """Decode token ids back into text.

        Args:
            ids: The token ids to decode.

        Returns:
            The decoded text. Reserved ids decode to their literal surface form. A byte
            sequence that is not valid UTF-8 (which only happens for ids assembled by hand,
            never for :meth:`encode` output) is decoded with ``errors="replace"``.
        """
        buffer = bytearray()
        parts: List[str] = []
        for token_id in ids:
            token_id = int(token_id)
            surface = self._special_surface.get(token_id)
            if surface is not None:
                if buffer:
                    parts.append(buffer.decode("utf-8", errors="replace"))
                    buffer = bytearray()
                parts.append(surface)
                continue
            payload = self._id_to_bytes[token_id]
            if payload is None:
                raise ValueError(f"token id {token_id} has no byte payload")
            buffer.extend(payload)
        if buffer:
            parts.append(buffer.decode("utf-8", errors="replace"))
        return "".join(parts)

    @property
    def vocab_size(self) -> int:
        """Return ``V``, the number of ids in the vocabulary."""
        return self._vocab_size

    @property
    def pad_id(self) -> int:
        """Return the id of ``<pad>``."""
        return _PAD_ID

    @property
    def bos_id(self) -> int:
        """Return the id of ``<bos>``."""
        return _BOS_ID

    @property
    def eos_id(self) -> int:
        """Return the id of ``<eos>``."""
        return _EOS_ID

    @property
    def digit_ids(self) -> List[int]:
        """Return the ten digit ids; ``digit_ids[i]`` is the id of ``str(i)``."""
        return list(self._digit_ids)

    def is_digit_id(self, token_id: int) -> bool:
        """Return whether ``token_id`` is one of the ten single-digit ids.

        Args:
            token_id: The id to test.

        Returns:
            ``True`` for exactly the ten digit ids.
        """
        return int(token_id) in self._digit_id_set

    @property
    def artifact_hash(self) -> str:
        """Return the hex SHA-256 digest of the tokenizer model file."""
        return self._artifact_hash

    # --------------------------------------------------------------------------------------
    # Backend-specific extras (not part of the Tokenizer contract)
    # --------------------------------------------------------------------------------------

    @property
    def model_path(self) -> Path:
        """Return the path this tokenizer was loaded from."""
        return self._model_path

    @property
    def backend(self) -> str:
        """Return the backend name, ``"byte_bpe"``."""
        return "byte_bpe"

    def token_bytes(self, token_id: int) -> Optional[bytes]:
        """Return the raw bytes a token id stands for.

        Args:
            token_id: The id to inspect.

        Returns:
            The token's byte payload, or ``None`` for a reserved id.

        Raises:
            IndexError: If ``token_id`` is outside the vocabulary.
        """
        return self._id_to_bytes[int(token_id)]

    def byte_token_ids(self) -> List[int]:
        """Return the ids of the 256 base byte tokens.

        Returns:
            ``[0, 1, ..., 255]`` for this backend.
        """
        return list(range(BYTE_VOCAB_SIZE))

    def __repr__(self) -> str:
        """Return a debugging representation."""
        return (
            f"ByteLevelBPETokenizer(vocab_size={self._vocab_size}, "
            f"merges={len(self._merges)}, path={str(self._model_path)!r})"
        )


def default_sentencepiece_train_args(vocab_size: int = 8000) -> Dict[str, Any]:
    """Return the SentencePiece trainer arguments of the reference design (docs/02 §13).

    The arguments implement byte-level BPE with NFKC off, whitespace preserved, digits
    force-split, and ``<pad>`` / ``<bos>`` / ``<eos>`` plus the ten digit symbols reserved
    as user-defined symbols so that no merge can ever produce them (docs/02 §14).

    RECORDED DEVIATION from docs/02 §13 ("no ``<unk>`` token at all"). SentencePiece's BPE
    trainer cannot express it: the ``<unk>`` symbol is required for every ``model_type`` except
    ``char``, so ``unk_id=-1`` aborts with ``<unk> must be defined.`` The symbol therefore
    EXISTS in the artifact, at ``unk_id=3`` — ids 0/1/2 are already pad/bos/eos, and reusing one
    of them aborts on an ``insert_id`` collision instead. The behavioural half of the requirement
    still holds: with ``byte_fallback=True`` and ``character_coverage=1.0`` every input byte is
    representable, so ``<unk>`` is never emitted for ordinary text, which is what
    :meth:`SentencePieceTokenizer._verify_contract` asserts. The id MUST be held identical across
    variants A, B, and C: it does not change the merges, but it does shift the packed uint16 ids.

    Args:
        vocab_size: Target ``V``. docs/02 §13 recommends 8000.

    Returns:
        Keyword arguments for ``sentencepiece.SentencePieceTrainer.train``.
    """
    return {
        "model_type": "bpe",
        "vocab_size": int(vocab_size),
        "byte_fallback": True,
        "normalization_rule_name": "identity",
        "split_digits": True,
        "user_defined_symbols": list(SPECIAL_TOKENS) + list(DIGIT_CHARS),
        "pad_id": 0,
        "pad_piece": PAD_TOKEN,
        "bos_id": 1,
        "bos_piece": BOS_TOKEN,
        "eos_id": 2,
        "eos_piece": EOS_TOKEN,
        "unk_id": 3,
        "add_dummy_prefix": False,
        "treat_whitespace_as_suffix": False,
        "hard_vocab_limit": False,
        "character_coverage": 1.0,
    }


# Arguments that an older or differently-configured SentencePiece build MAY reject. They
# are dropped one at a time, and the drop MUST be recorded (the caller reports the returned
# list). The arguments that carry the digit-splitting and reservation requirements are
# deliberately absent: dropping them would silently change what the experiment measures.
# `unk_id` is absent too, and not because it is safe to drop: omitting it falls back to 0,
# which collides with the `pad_id=0` reservation and turns a clear error into a confusing one.
_OPTIONAL_SP_ARGS: Tuple[str, ...] = (
    "treat_whitespace_as_suffix",
    "hard_vocab_limit",
    "normalization_rule_name",
    "character_coverage",
    "add_dummy_prefix",
)


class SentencePieceTokenizer:
    """SentencePiece byte-level BPE tokenizer (docs/02 §13 recommendation).

    The artifact is a single self-contained protobuf file, so a run config can pin one file
    hash and be reproducible (docs/02 §5). Digit splitting is *verified empirically* at
    construction time rather than assumed from ``split_digits=True``.

    Raises:
        ImportError: If ``sentencepiece`` is not importable; use
            :class:`ByteLevelBPETokenizer` instead.
    """

    def __init__(self, model_path: str | Path) -> None:
        """Load a SentencePiece model and verify the tokenizer contract.

        Args:
            model_path: Path to the ``.model`` file written by
                ``SentencePieceTrainer.train``.

        Raises:
            ImportError: If ``sentencepiece`` is not installed.
            FileNotFoundError: If ``model_path`` does not exist.
            ValueError: If the artifact violates the tokenizer contract.
        """
        try:
            import sentencepiece as spm
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "sentencepiece is not importable, so SentencePieceTokenizer cannot be used; "
                "train and load a ByteLevelBPETokenizer instead"
            ) from exc

        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"tokenizer model not found: {path}")
        processor = spm.SentencePieceProcessor()
        processor.Load(str(path))
        self._proc = processor
        self._model_path = path
        self._artifact_hash = _sha256_file(path)
        self._train_adaptations: List[str] = []

        self._pad_id = self._require_piece(PAD_TOKEN)
        self._bos_id = self._require_piece(BOS_TOKEN)
        self._eos_id = self._require_piece(EOS_TOKEN)
        self._special_surface = {
            self._pad_id: PAD_TOKEN,
            self._bos_id: BOS_TOKEN,
            self._eos_id: EOS_TOKEN,
        }

        self._digit_ids: List[int] = []
        for digit in DIGIT_CHARS:
            piece_id = processor.piece_to_id(digit)
            if piece_id < 0 or processor.id_to_piece(piece_id) != digit:
                raise ValueError(
                    f"the artifact MUST contain the single-character symbol {digit!r} "
                    "(docs/02 §13)"
                )
            self._digit_ids.append(int(piece_id))
        if len(set(self._digit_ids)) != len(DIGIT_CHARS):
            raise ValueError("the ten digit symbols MUST occupy ten distinct ids")
        self._digit_id_set = frozenset(self._digit_ids)

        self._byte_ids: List[int] = []
        for value in range(BYTE_VOCAB_SIZE):
            piece = f"<0x{value:02X}>"
            piece_id = processor.piece_to_id(piece)
            if piece_id >= 0 and processor.id_to_piece(piece_id) == piece:
                self._byte_ids.append(int(piece_id))

        self._verify_contract()

    def _require_piece(self, piece: str) -> int:
        """Return the id of a required reserved piece.

        Args:
            piece: The reserved piece, for example ``"<pad>"``.

        Returns:
            The id of the piece.

        Raises:
            ValueError: If the artifact does not contain the piece.
        """
        piece_id = self._proc.piece_to_id(piece)
        if piece_id < 0 or self._proc.id_to_piece(piece_id) != piece:
            raise ValueError(f"the artifact MUST contain the reserved piece {piece!r}")
        return int(piece_id)

    def _verify_contract(self) -> None:
        """Assert the tokenizer contract on the loaded artifact.

        Raises:
            ValueError: If a digit does not map to exactly one id, if a digit id does not
                decode back to its digit, or if a reserved id is produced by ordinary text.
        """
        for index, digit in enumerate(DIGIT_CHARS):
            ids = self.encode(digit)
            if ids != [self._digit_ids[index]]:
                raise ValueError(
                    f"digit {digit!r} MUST encode to exactly one id "
                    f"({self._digit_ids[index]}), got {ids}; check split_digits=True and the "
                    "user-defined digit symbols"
                )
            if self.decode(ids) != digit:
                raise ValueError(f"digit id {self._digit_ids[index]} MUST decode back to {digit!r}")
        for reserved in (self._pad_id, self._bos_id, self._eos_id):
            if reserved in self.encode("the quick brown fox 1234"):
                raise ValueError("a reserved id MUST NOT be produced by encoding ordinary text")

    @classmethod
    def train(
        cls,
        input_files: Sequence[str | Path],
        model_prefix: str | Path,
        vocab_size: int = 8000,
        **overrides: Any,
    ) -> SentencePieceTokenizer:
        """Train a SentencePiece byte-level BPE model.

        Args:
            input_files: Text files to train on.
            model_prefix: Destination prefix; SentencePiece writes ``<prefix>.model``.
            vocab_size: Target ``V``. docs/02 §13 recommends 8000.
            **overrides: Extra or replacement SentencePiece trainer arguments.

        Returns:
            The trained tokenizer, loaded from ``<model_prefix>.model``.

        Raises:
            ImportError: If ``sentencepiece`` is not installed.
            RuntimeError: If every argument adaptation attempt failed.
        """
        try:
            import sentencepiece as spm
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "sentencepiece is not importable, so a SentencePiece model cannot be trained; "
                "use ByteLevelBPETokenizer.train instead"
            ) from exc

        args = default_sentencepiece_train_args(vocab_size)
        args.update(overrides)
        args["input"] = ",".join(str(path) for path in input_files)
        args["model_prefix"] = str(model_prefix)

        adapted = _train_sentencepiece_with_adaptation(spm, args)
        if adapted:
            _LOGGER.warning(
                "the installed SentencePiece rejected %s; the model was trained without "
                "them. This deviation MUST be recorded in the run config and applied "
                "identically to variants A, B, and C",
                ", ".join(adapted),
            )
        tokenizer = cls(f"{args['model_prefix']}.model")
        tokenizer._train_adaptations = adapted
        return tokenizer

    @property
    def train_adaptations(self) -> List[str]:
        """Return the trainer arguments that had to be dropped, if any."""
        return list(self._train_adaptations)

    # --------------------------------------------------------------------------------------
    # Tokenizer contract
    # --------------------------------------------------------------------------------------

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """Encode text into token ids.

        Args:
            text: The text to encode.
            add_bos: Whether to prepend the ``<bos>`` id.
            add_eos: Whether to append the ``<eos>`` id.

        Returns:
            The token ids, in order.
        """
        ids = [int(value) for value in self._proc.encode(text)]
        if add_bos:
            ids.insert(0, self._bos_id)
        if add_eos:
            ids.append(self._eos_id)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        """Decode token ids back into text.

        Args:
            ids: The token ids to decode.

        Returns:
            The decoded text. Reserved ids decode to their literal surface form rather than
            to the empty string, so that a round trip through ``add_bos`` / ``add_eos``
            stays visible.
        """
        parts: List[str] = []
        buffer: List[int] = []
        for token_id in ids:
            token_id = int(token_id)
            surface = self._special_surface.get(token_id)
            if surface is not None:
                if buffer:
                    parts.append(self._proc.decode(buffer))
                    buffer = []
                parts.append(surface)
                continue
            buffer.append(token_id)
        if buffer:
            parts.append(self._proc.decode(buffer))
        return "".join(parts)

    @property
    def vocab_size(self) -> int:
        """Return ``V``, the number of ids in the vocabulary."""
        return int(self._proc.get_piece_size())

    @property
    def pad_id(self) -> int:
        """Return the id of ``<pad>``."""
        return self._pad_id

    @property
    def bos_id(self) -> int:
        """Return the id of ``<bos>``."""
        return self._bos_id

    @property
    def eos_id(self) -> int:
        """Return the id of ``<eos>``."""
        return self._eos_id

    @property
    def digit_ids(self) -> List[int]:
        """Return the ten digit ids; ``digit_ids[i]`` is the id of ``str(i)``."""
        return list(self._digit_ids)

    def is_digit_id(self, token_id: int) -> bool:
        """Return whether ``token_id`` is one of the ten single-digit ids.

        Args:
            token_id: The id to test.

        Returns:
            ``True`` for exactly the ten digit ids.
        """
        return int(token_id) in self._digit_id_set

    @property
    def artifact_hash(self) -> str:
        """Return the hex SHA-256 digest of the tokenizer model file."""
        return self._artifact_hash

    # --------------------------------------------------------------------------------------
    # Backend-specific extras (not part of the Tokenizer contract)
    # --------------------------------------------------------------------------------------

    @property
    def model_path(self) -> Path:
        """Return the path this tokenizer was loaded from."""
        return self._model_path

    @property
    def backend(self) -> str:
        """Return the backend name, ``"sentencepiece"``."""
        return "sentencepiece"

    def token_bytes(self, token_id: int) -> Optional[bytes]:
        """Return the raw bytes a token id stands for.

        Args:
            token_id: The id to inspect.

        Returns:
            The token's byte payload, ``None`` for a reserved id, or ``None`` when the piece
            is not a byte-fallback piece.
        """
        token_id = int(token_id)
        if token_id in self._special_surface:
            return None
        piece = self._proc.id_to_piece(token_id)
        if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
            try:
                return bytes([int(piece[3:5], 16)])
            except ValueError:  # pragma: no cover - defensive
                return None
        return None

    def byte_token_ids(self) -> List[int]:
        """Return the ids of the byte-fallback tokens discovered in the artifact.

        Returns:
            The ids of ``<0x00>`` .. ``<0xFF>``, in byte order. The list is empty when the
            artifact was not trained with ``byte_fallback=True``.
        """
        return list(self._byte_ids)

    def __repr__(self) -> str:
        """Return a debugging representation."""
        return (
            f"SentencePieceTokenizer(vocab_size={self.vocab_size}, "
            f"path={str(self._model_path)!r})"
        )


def _train_sentencepiece_with_adaptation(spm: Any, args: Dict[str, Any]) -> List[str]:
    """Train a SentencePiece model, dropping arguments the installed build rejects.

    Args:
        spm: The imported ``sentencepiece`` module.
        args: The full trainer argument mapping.

    Returns:
        The names of the arguments that had to be dropped, in the order they were dropped.
        An empty list means the reference argument set was accepted verbatim.

    Raises:
        RuntimeError: If no adaptation succeeded. The original error is chained.
    """
    attempts: List[List[str]] = [[]]
    for name in _OPTIONAL_SP_ARGS:
        if name in args:
            attempts.append([name])
    attempts.append([name for name in _OPTIONAL_SP_ARGS if name in args])

    first_error: Optional[Exception] = None
    for dropped in attempts:
        candidate = {key: value for key, value in args.items() if key not in dropped}
        try:
            spm.SentencePieceTrainer.train(**candidate)
        except Exception as exc:  # noqa: BLE001 - the library raises bare RuntimeError
            if first_error is None:
                first_error = exc
            _LOGGER.debug("SentencePiece rejected %s: %s", sorted(dropped) or "nothing", exc)
            continue
        return dropped
    raise RuntimeError(
        "SentencePiece training failed with every argument adaptation; the first error was: "
        f"{first_error}"
    ) from first_error


def load_tokenizer(path: str | Path) -> Tokenizer:
    """Load a tokenizer, dispatching on the artifact's file extension.

    A ``.model`` file is a SentencePiece artifact. A ``.json`` file is a
    :class:`ByteLevelBPETokenizer` artifact. For any other path, a sibling ``<stem>.json``
    is used when it exists, which is what makes a fallback model discoverable next to the
    ``.model`` path a run config names.

    Args:
        path: The tokenizer artifact path.

    Returns:
        A tokenizer satisfying the :class:`Tokenizer` contract.

    Raises:
        FileNotFoundError: If no artifact can be found.
        ImportError: If a SentencePiece artifact is requested and ``sentencepiece`` is not
            installed.
        ValueError: If the extension is not recognised and no sidecar exists.
    """
    target = Path(path)
    if target.suffix == ".model":
        if target.is_file():
            return SentencePieceTokenizer(target)
        # A run configured for SentencePiece but built on a machine without it falls back to
        # the byte-level BPE artifact written next to the missing .model (docs/02 §14).
        model_sidecar = target.with_suffix(".json")
        if model_sidecar.is_file():
            _LOGGER.warning(
                "tokenizer path %s has no '.model' file; loading the byte-level BPE sidecar "
                "%s. The backend and artifact hash MUST be recorded in the run config",
                target,
                model_sidecar,
            )
            return ByteLevelBPETokenizer(model_sidecar)
        raise FileNotFoundError(
            f"no tokenizer artifact found: expected {target} or its '.json' sidecar {model_sidecar}"
        )
    if target.suffix == ".json":
        return ByteLevelBPETokenizer(target)
    sidecar = target.with_suffix(".json")
    if sidecar.is_file():
        _LOGGER.warning(
            "tokenizer path %s has an unrecognised extension; falling back to the byte-level "
            "BPE sidecar %s. The backend and artifact hash MUST be recorded in the run config",
            target,
            sidecar,
        )
        return ByteLevelBPETokenizer(sidecar)
    if target.is_file():
        raise ValueError(
            f"cannot dispatch on tokenizer path {target}: expected a '.model' (SentencePiece) "
            "or '.json' (byte-level BPE) artifact"
        )
    raise FileNotFoundError(f"no tokenizer artifact found at {target}")
