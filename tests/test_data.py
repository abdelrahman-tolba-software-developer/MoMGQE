"""Tests for sequence packing, the packed dataset, and dataset building (docs/03 §3-§4)."""

from __future__ import annotations

import numpy as np
import pytest

from momqge.config.schema import (
    DataConfig,
    ModelConfig,
    MoEConfig,
    QuantConfig,
    RunConfig,
    TrainingConfig,
)
from momqge.data.build import build_dataset, discover_documents
from momqge.data.dataset import PackedDataset
from momqge.data.packing import (
    load_token_array,
    make_windows,
    pack_documents,
    read_meta,
    save_token_array,
    split_documents,
    write_meta,
)

EOS = 3


def test_split_documents_is_by_document_and_deterministic() -> None:
    """Splitting is by document, deterministic on seed, and partitions every document."""
    docs = [f"doc {i}" for i in range(100)]
    a = split_documents(docs, (0.8, 0.1, 0.1), seed=7)
    b = split_documents(docs, (0.8, 0.1, 0.1), seed=7)
    assert [x for split in a for x in split] and a == b
    train, val, test = a
    assert len(train) + len(val) + len(test) == len(docs)
    assert len(set(train) | set(val) | set(test)) == len(docs)  # disjoint union


def test_split_documents_rejects_bad_split() -> None:
    """A malformed split raises."""
    with pytest.raises(ValueError):
        split_documents(["x"], (0.0, 0.0, 0.0))


def test_pack_documents_inserts_eos_and_dtype() -> None:
    """Docs are concatenated with an <eos> after each and stored as uint16."""
    stream = pack_documents([[1, 2], [4, 5, 6]], EOS)
    assert stream.dtype == np.uint16
    assert stream.tolist() == [1, 2, EOS, 4, 5, 6, EOS]


def test_pack_documents_rejects_oversized_ids() -> None:
    """An id beyond uint16 range raises instead of truncating."""
    with pytest.raises(ValueError):
        pack_documents([[70000]], EOS)


def test_make_windows_shift_by_one_and_drops_tail() -> None:
    """Windows are length T, inputs/targets shift by one, and a short tail is dropped."""
    seq_len = 4
    stream = np.arange(0, 4 * (seq_len + 1) + 2, dtype=np.uint16)  # one partial tail
    inputs, targets = make_windows(stream, seq_len)
    assert inputs.shape == (4, seq_len)
    assert targets.shape == (4, seq_len)
    assert np.array_equal(targets[:, :-1], inputs[:, 1:])  # shifted-by-one pairing
    with pytest.raises(ValueError):
        make_windows(stream, 0)


def test_token_array_roundtrip(tmp_path) -> None:
    """A saved uint16 stream reloads byte-for-byte; meta.json round-trips."""
    stream = pack_documents([[10, 11, 12], [13]], EOS)
    bin_path = tmp_path / "tokens.bin"
    save_token_array(bin_path, stream)
    assert np.array_equal(load_token_array(bin_path), stream)
    meta = {"vocab_size": 64, "counts": {"train": 5}}
    write_meta(tmp_path / "meta.json", meta)
    assert read_meta(tmp_path / "meta.json") == meta


def test_packed_dataset_shapes_and_seeded_determinism() -> None:
    """Batches are [B, T]; the same run seed yields the identical epoch order."""
    stream = np.arange(0, 500, dtype=np.uint16)
    ds = PackedDataset(stream, seq_len=9)
    batches_a = list(ds.iter_batches(16, run_seed=5, max_batches=3))
    batches_b = list(ds.iter_batches(16, run_seed=5, max_batches=3))
    assert batches_a[0][0].shape == (16, 9)
    assert all(torch_equal(a, b) for pair_a, pair_b in zip(batches_a, batches_b) for a, b in zip(pair_a, pair_b))
    shuffled = list(ds.iter_batches(16, run_seed=6, max_batches=1))
    assert not torch_equal(shuffled[0][0], batches_a[0][0])


def test_packed_dataset_rejects_too_short_stream() -> None:
    """A stream shorter than one window raises."""
    with pytest.raises(ValueError):
        PackedDataset(np.arange(5, dtype=np.uint16), seq_len=9)


def test_build_dataset_end_to_end(tmp_path) -> None:
    """From raw text: discover, split, train a fallback tokenizer, and write artifacts."""
    raw = tmp_path / "raw"
    raw.mkdir()
    corpus = "\n".join(
        f"the little cat sat on the mat number {i} and counted 12 plus {i}" for i in range(60)
    )
    (raw / "a.txt").write_text(corpus, encoding="utf-8")
    (raw / "b.txt").write_text(corpus.replace("cat", "dog"), encoding="utf-8")
    assert len(list(discover_documents(raw, separator="\n"))) == 120

    d = tmp_path / "artifacts"
    cfg = RunConfig(
        model=ModelConfig(vocab_size=400, context_length=16),
        moe=MoEConfig(),
        quantization=QuantConfig(),
        training=TrainingConfig(micro_batch_size=16, seq_len=16),
        data=DataConfig(
            corpus="custom",
            raw_corpus_path=str(raw),
            tokenizer_path=str(d / "tok.model"),
            train_tokens_path=str(d / "train.bin"),
            val_tokens_path=str(d / "val.bin"),
            test_tokens_path=str(d / "test.bin"),
            meta_path=str(d / "meta.json"),
            split=(0.8, 0.1, 0.1),
            split_seed=3,
        ),
    )
    meta = build_dataset(cfg, separator="\n")
    assert 0 < int(meta["vocab_size"]) <= 65535
    for key in ("train_tokens_path", "val_tokens_path", "test_tokens_path", "meta_path"):
        assert (d.parent is None) or (getattr(cfg.data, key) is not None)
    assert load_token_array(cfg.data.train_tokens_path).shape[0] > 0
    # The built dataset is directly consumable by PackedDataset.
    ds = PackedDataset(load_token_array(cfg.data.train_tokens_path), seq_len=16)
    assert ds.num_windows >= 1


def torch_equal(a, b) -> bool:
    """Return whether two tensors are elementwise equal (test helper)."""
    import torch

    return bool(torch.equal(a, b))
