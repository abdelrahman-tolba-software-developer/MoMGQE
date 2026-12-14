"""Tests for autoregressive inference (docs/06 §3)."""

from __future__ import annotations

import pytest
import torch

from momgqe.inference import generate
from momgqe.models import build_model
from tests.test_models import _tiny_cfg

VOCAB = 64


def _model():
    """Build a tiny trained-shape model for generation tests."""
    torch.manual_seed(0)
    cfg = _tiny_cfg(vocab_size=VOCAB, context_length=16)
    return build_model(cfg)


def test_greedy_is_deterministic() -> None:
    """temperature=0 yields identical continuations across calls."""
    model = _model()
    prompt = torch.randint(1, VOCAB, (1, 4))
    a = generate(model, prompt, max_new_tokens=8, context_length=16, temperature=0)
    b = generate(model, prompt, max_new_tokens=8, context_length=16, temperature=0)
    assert torch.equal(a, b)
    assert a.shape == (1, 12)
    assert torch.equal(a[:, :4], prompt)


def test_sampling_shapes_and_range() -> None:
    """temperature>0 with top-k returns the right shape and in-range ids."""
    torch.manual_seed(1)
    model = _model()
    prompt = torch.randint(1, VOCAB, (2, 3))
    out = generate(model, prompt, max_new_tokens=5, context_length=16, temperature=0.9, top_k=10)
    assert out.shape == (2, 8)
    assert int(out.min()) >= 0 and int(out.max()) < VOCAB


def test_respects_context_length_cap() -> None:
    """Generation stops at context_length even if more tokens are requested."""
    model = _model()
    prompt = torch.randint(1, VOCAB, (1, 14))
    out = generate(model, prompt, max_new_tokens=20, context_length=16, temperature=0)
    assert out.size(1) == 16


def test_rejects_bad_args() -> None:
    """Negative temperature, a 1-D prompt, and a full prompt all raise."""
    model = _model()
    with pytest.raises(ValueError):
        generate(model, torch.ones(1, 3, dtype=torch.long), max_new_tokens=2, context_length=16, temperature=-0.1)
    with pytest.raises(ValueError):
        generate(model, torch.ones(3, dtype=torch.long), max_new_tokens=2, context_length=16)
    with pytest.raises(ValueError):
        generate(model, torch.ones(1, 16, dtype=torch.long), max_new_tokens=2, context_length=16)
