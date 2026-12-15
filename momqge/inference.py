"""Autoregressive inference for MoMGQE (docs/06).

This is a reference decoder, not a deployed one. It re-runs the full forward over the growing
context each step (no KV cache) — correct and simple, ``O(T^2)`` in the context, which is fine
for the ``T = 256`` starter scale. The fake-quantized model already emits the deployment
numerics through the STE, so generated text reflects quantization effects (docs/06 §2).

Decoding strategies supported, per docs/06 §3:

* greedy (``temperature = 0``): argmax; deterministic, used for the exact-task probes;
* temperature sampling: ``softmax(logits / temperature)``;
* top-k filtering: keep the ``k`` highest logits before sampling.

Nothing here changes training numerics; it only consumes ``model.forward``.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["generate", "generate_text"]


@torch.no_grad()
def generate(
    model: nn.Module,
    prompt_ids: Tensor,
    *,
    max_new_tokens: int,
    context_length: int,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
    eos_id: Optional[int] = None,
) -> Tensor:
    """Extend ``prompt_ids`` by up to ``max_new_tokens`` autoregressively.

    Args:
        model: A :class:`~momgqe.models.transformer.MoMGQE` in ``eval()`` mode.
        prompt_ids: Long tensor ``[B, T0]`` of prompt token ids (already on any device; it is
            moved to the model device).
        max_new_tokens: Upper bound on newly generated tokens per row.
        context_length: Hard cap on total sequence length (``model``'s trained context).
        temperature: Sampling temperature; ``0`` selects greedy argmax.
        top_k: If set and sampling, restrict to the ``k`` most likely tokens.
        eos_id: If set, stop a row early once ``<eos>`` is generated (batch stops when ALL rows
            have emitted it).

    Returns:
        Long tensor ``[B, T0 + generated]`` = prompt followed by new tokens.

    Raises:
        ValueError: If ``temperature`` is negative or the prompt already exceeds ``context_length``.
    """
    if temperature < 0:
        raise ValueError(f"temperature MUST be >= 0, got {temperature}")
    device = next(model.parameters()).device
    ids = prompt_ids.to(device).long()
    if ids.dim() != 2:
        raise ValueError(f"prompt_ids MUST be 2-D [B, T0], got shape {tuple(ids.shape)}")
    if ids.size(1) >= context_length:
        raise ValueError(
            f"prompt length {ids.size(1)} already fills context_length {context_length}"
        )
    model.eval()
    finished = torch.zeros(ids.size(0), dtype=torch.bool, device=device)
    for _ in range(max_new_tokens):
        if ids.size(1) >= context_length:
            break
        logits, _, _ = model(ids)
        next_logits = logits[:, -1, :]  # [B, V]
        if temperature > 0.0:
            next_logits = next_logits / temperature
            if top_k is not None and top_k > 0:
                k = min(top_k, next_logits.size(-1))
                kth = torch.topk(next_logits, k, dim=-1).values[:, -1:]
                next_logits = next_logits.masked_fill(next_logits < kth, float("-inf"))
            probs = F.softmax(next_logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
        else:
            nxt = next_logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        if eos_id is not None:
            finished = finished | (nxt.squeeze(1) == eos_id)
            if bool(finished.all()):
                break
    return ids


def generate_text(
    model: nn.Module,
    tokenizer: object,
    prompt: str,
    *,
    max_new_tokens: int,
    context_length: int,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
) -> str:
    """Encode a text prompt, :func:`generate`, and decode the newly produced tokens.

    Args:
        model: A trained MoMGQE in any mode (set to ``eval`` internally by :func:`generate`).
        tokenizer: A :class:`~momgqe.data.tokenizer.Tokenizer` (duck-typed on ``encode`` /
            ``decode`` / ``bos_id`` / ``eos_id``).
        prompt: The conditioning text.
        max_new_tokens: Upper bound on new tokens.
        context_length: Cap on total sequence length.
        temperature: Sampling temperature; ``0`` is greedy.
        top_k: Optional top-k filter when sampling.

    Returns:
        The decoded continuation (prompt text is not repeated).
    """
    encode = getattr(tokenizer, "encode")
    bos_id = getattr(tokenizer, "bos_id", None)
    eos_id = getattr(tokenizer, "eos_id", None)
    prompt_ids: List[int] = list(encode(prompt, add_bos=True)) if bos_id is not None else list(encode(prompt))
    out = generate(
        model,
        torch.tensor([prompt_ids], dtype=torch.long),
        max_new_tokens=max_new_tokens,
        context_length=context_length,
        temperature=temperature,
        top_k=top_k,
        eos_id=eos_id,
    )
    new_ids = out[0, len(prompt_ids):].tolist()
    return getattr(tokenizer, "decode")(new_ids)
