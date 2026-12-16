"""Tests for checkpoint save/resume and the run manifest (docs/03 §11)."""

from __future__ import annotations

import pytest
import torch

from momqge.inference import generate
from momqge.models import build_model
from momqge.training import Trainer, build_manifest, load_checkpoint, write_manifest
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


def test_manifest_records_the_device_the_run_used() -> None:
    """The hardware field names the run's device, not whatever ``auto`` would pick (docs/03 §11.3).

    Regression: ``build_manifest`` used ``resolve_device("auto")``, so an explicit ``--device cpu``
    run on a machine with MPS available was recorded as an ``mps`` run -- a false statement in the
    field that exists to make bit-level reproduction auditable.
    """
    cfg = _tiny_cfg(vocab_size=VOCAB, context_length=16)
    model = torch.nn.Module()
    # ``meta`` is a device no resolver would ever auto-select, so the assertion is host-independent.
    model.weight = torch.nn.Parameter(torch.empty(4, device="meta"))
    assert build_manifest(cfg, run_id="r-d1", variant="C", seed=0, model=model)["hardware"]["device"] == "meta"

    # Without a model to inspect, the resolved config must still win over the host default.
    cfg.training.device = "cpu"
    assert build_manifest(cfg, run_id="r-d2", variant="C", seed=0)["hardware"]["device"] == "cpu"


# --------------------------------------------------------------------------- #
# v2 checkpoint contract (plan §13): the format gate and the controller state
# --------------------------------------------------------------------------- #


def _saved_trainer(tmp_path, **cfg_kwargs):
    """Train a tiny run for two steps and save it.

    Args:
        tmp_path: Directory for the checkpoint.
        **cfg_kwargs: Extra overrides for the tiny config.

    Returns:
        A ``(payload_path, cfg)`` pair.
    """
    torch.manual_seed(0)
    cfg = _tiny_cfg(vocab_size=VOCAB, context_length=16, **cfg_kwargs)
    trainer = Trainer(cfg, build_model(cfg))
    trainer.train(_train_batches(), max_steps=2)
    return trainer.save_checkpoint(tmp_path / "ck.pt"), cfg


def test_checkpoint_is_format_version_two(tmp_path) -> None:
    """v2 writes ``format_version == 2``, the gate that makes a v1 file fail loudly."""
    path, _ = _saved_trainer(tmp_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert int(payload["format_version"]) == 2, (
        "bumping this is the ONLY thing that stops a v1 checkpoint resuming with missing keys"
    )


@pytest.mark.parametrize(("version", "fragment"), [(1, "v1"), (3, "newer than supported")])
def test_foreign_checkpoint_versions_are_refused(tmp_path, version: int, fragment: str) -> None:
    """Neither an older nor a newer ``format_version`` may be resumed silently."""
    path, cfg = _saved_trainer(tmp_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload = {**payload, "format_version": version}
    stale = tmp_path / f"v{version}.pt"
    torch.save(payload, stale)

    trainer = Trainer(cfg, build_model(cfg))
    with pytest.raises(ValueError, match=fragment):
        load_checkpoint(stale, trainer)


@pytest.mark.parametrize("mutate", ["drop_alpha", "transposed_alpha", "wrong_expert_count"])
def test_malformed_controller_parameter_is_refused(tmp_path, mutate: str) -> None:
    """A v2 payload whose ``precision.alpha`` is absent or misshapen must not half-load."""
    path, cfg = _saved_trainer(tmp_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model_state = dict(payload["model"])
    if mutate == "drop_alpha":
        del model_state["precision.alpha"]
    elif mutate == "transposed_alpha":
        model_state["precision.alpha"] = model_state["precision.alpha"].transpose(0, 1).contiguous()
    else:
        model_state["precision.alpha"] = model_state["precision.alpha"][:1]
    torch.save({**payload, "model": model_state}, path)

    trainer = Trainer(cfg, build_model(cfg))
    with pytest.raises(ValueError, match="precision.alpha"):
        load_checkpoint(path, trainer)


def test_controller_runtime_state_survives_a_resume(tmp_path) -> None:
    """``tau`` and the Stage-4 ``hard`` flag are restored, not reset to their constructor values.

    Resuming a hardened run as a soft run would silently change the operator that produced the
    checkpoint, so the flags are part of the contract and not merely reported metadata.
    """
    path, cfg = _saved_trainer(tmp_path)
    source = Trainer(cfg, build_model(cfg))
    source.resume(str(path))
    source.set_precision_stage(hard=True, temperature=0.25)
    assert source.model.precision.hard is True
    path2 = source.save_checkpoint(tmp_path / "hard.pt")

    fresh = Trainer(cfg, build_model(cfg))
    assert fresh.model.precision.hard is False, "a new trainer must start soft"
    fresh.resume(str(path2))
    assert fresh.model.precision.hard is True
    assert float(fresh.model.precision.tau) == pytest.approx(0.25)


def test_checkpoint_records_the_precision_contract(tmp_path) -> None:
    """The block docs/04 §14.7 and docs/03 §14.5 make auditable: both conventions, plus the readings."""
    path, _ = _saved_trainer(tmp_path)
    block = torch.load(path, map_location="cpu", weights_only=True)["precision"]
    for key in (
        "tau",
        "hard",
        "selected_bits",
        "selected_levels",
        "budget_target",
        "budget_reading",
        "router_widths",
        "costs_physical",
        "costs_theoretical",
        "lambda_z",
        "lambda_budget",
    ):
        assert key in block, f"checkpoint metadata lost {key!r}"
    assert block["budget_reading"] == "pool", "Reading 2 is the documented budget semantics"
    # Both vectors, never one merged number.
    assert list(block["costs_physical"]) == [2.0, 2.0, 4.0, 8.0]
    assert block["costs_theoretical"][0] == pytest.approx(1.585)
    assert len(block["selected_bits"]) == len(block["selected_levels"]) == int(block["num_experts"])

