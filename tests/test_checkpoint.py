"""Tests for checkpoint save/resume and the run manifest (docs/03 §11)."""

from __future__ import annotations

import torch

from momgqe.inference import generate
from momgqe.models import build_model
from momgqe.training import Trainer, build_manifest, write_manifest
from tests.test_models import _tiny_cfg

VOCAB = 64


def _train_batches():
    """Infinite random (inputs, targets) batches sized for the tiny config."""
    while True:
        ids = torch.randint(1, VOCAB, (16, 16), dtype=torch.long)
        yield ids[:, :-1], ids[:, 1:]


def test_save_and_resume_restores_weights_and_step(tmp_path) -> None:
    """A resumed trainer reproduces the saved latent weights and continues the step count."""
    torch.manual_seed(0)
    cfg = _tiny_cfg(vocab_size=VOCAB, context_length=16)
    trainer = Trainer(cfg, build_model(cfg))
    trainer.train(_train_batches(), max_steps=3)
    snapshot = {k: v.detach().clone() for k, v in trainer.model.state_dict().items()}
    ckpt = trainer.save_checkpoint(tmp_path / "ck.pt")
    assert ckpt.is_file()

    fresh = Trainer(cfg, build_model(cfg))
    step = fresh.resume(str(ckpt))
    assert step == 3
    for key, value in fresh.model.state_dict().items():
        assert torch.equal(value, snapshot[key]), key

    fresh.train(_train_batches(), max_steps=1)
    assert fresh.global_step == 4


def test_resume_weights_only_load_is_safe(tmp_path) -> None:
    """A checkpoint loads via weights_only and the reloaded model still generates."""
    torch.manual_seed(0)
    cfg = _tiny_cfg(vocab_size=VOCAB, context_length=16)
    trainer = Trainer(cfg, build_model(cfg))
    trainer.train(_train_batches(), max_steps=2)
    ckpt = trainer.save_checkpoint(tmp_path / "ck2.pt", dataset_hash="abc", tokenizer_hash="def")

    restored = Trainer(cfg, build_model(cfg))
    restored.resume(str(ckpt))
    out = generate(
        restored.model, torch.randint(1, VOCAB, (1, 4)), max_new_tokens=4, context_length=16, temperature=0
    )
    assert out.shape == (1, 8)


def test_manifest_records_provenance(tmp_path) -> None:
    """build_manifest + write_manifest persist the auditable run fields (docs/03 §11.4)."""
    cfg = _tiny_cfg(vocab_size=VOCAB, context_length=16)
    manifest = build_manifest(
        cfg, run_id="r1", variant="C", seed=5,
        dataset_hash="d", tokenizer_hash="t", final_metrics={"val_ppl": 12.3},
    )
    for key in ("run_id", "variant", "seed", "resolved_config", "final_metrics", "hardware", "library_versions"):
        assert key in manifest
    path = write_manifest(tmp_path / "manifest.json", manifest)
    assert path.is_file()
    assert manifest["final_metrics"]["val_ppl"] == 12.3
