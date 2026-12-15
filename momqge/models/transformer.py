"""The MoMGQE decoder-only Transformer and its configuration-driven builder (docs/01 §3, §9).

One block is the pre-norm residual pair of docs/01 §3.4:

``h1 = h + Attn(RMSNorm(h))`` then ``h2 = h1 + MoE(RMSNorm(h1))``

so the residual stream stays in FP16 under autocast while each branch normalizes first. The
full model is the canonical stack: INT8 token embedding -> ``n_layers`` blocks -> final
RMSNorm -> untied FP16 LM head (docs/01 §9). Tying is structurally impossible here because
the embedding is INT8 and the head is FP16 (``model.tie_word_embeddings`` is rejected by the
schema).

:func:`build_model` is the single place that reads a :class:`~momgqe.config.schema.RunConfig`
and turns every documented field into a concrete layer argument, so the model definition and
the configuration contract stay in one readable mapping.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn

from momgqe.config.schema import RunConfig
from momgqe.models.attention import CausalSelfAttention
from momgqe.models.moe import MoELayer
from momgqe.models.norm import RMSNorm
from momgqe.models.rope import RoPE
from momgqe.quantization.layers import QuantEmbedding

__all__ = ["MoMGQE", "TransformerBlock", "build_model"]


class TransformerBlock(nn.Module):
    """Pre-norm attention + MoE residual block.

    Shapes: input ``[B, T, d_model]`` -> output ``[B, T, d_model]``. The block records its
    last MoE auxiliary loss and routing telemetry on instance attributes so the model can
    aggregate them without threading extra return values through every ``forward``.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        rms_norm_eps: float = 1e-5,
        quantize_attention: bool = True,
        rope: Optional[RoPE] = None,
        int8_eps: float = 1e-8,
        act_eps: float = 1e-8,
        moe_kwargs: Optional[Dict[str, object]] = None,
    ) -> None:
        """Build the two norms, the attention sublayer, and the MoE sublayer.

        Args:
            d_model: Residual-stream width ``d``.
            n_heads: Attention head count.
            d_ff: SwiGLU hidden width for the experts.
            rms_norm_eps: RMSNorm epsilon (inside the sqrt).
            quantize_attention: Whether Q/K/V/O use INT8 fake quantization.
            rope: Shared RoPE table, or ``None`` when positional encoding is disabled.
            int8_eps: INT8 weight scale floor for attention and precise experts.
            act_eps: INT8 activation scale floor throughout the block.
            moe_kwargs: Keyword arguments forwarded to :class:`MoELayer`.
        """
        super().__init__()
        self.norm_attn = RMSNorm(d_model, eps=rms_norm_eps)
        self.attn = CausalSelfAttention(
            d_model,
            n_heads,
            quantize=quantize_attention,
            weight_eps=int8_eps,
            act_eps=act_eps,
            rope=rope,
        )
        self.norm_moe = RMSNorm(d_model, eps=rms_norm_eps)
        self.moe = MoELayer(d_model, d_ff, **(moe_kwargs or {}))
        # Populated on every forward; read by the model to aggregate loss and telemetry.
        self.last_aux_loss: Tensor = torch.zeros(())
        self.last_metrics: Dict[str, float] = {}

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Apply the two pre-norm residual sublayers.

        Args:
            x: Residual stream ``[B, T, d_model]``.
            attention_mask: Optional additive causal mask passed through to attention.

        Returns:
            The updated residual stream ``[B, T, d_model]``.
        """
        h = x + self.attn(self.norm_attn(x), attention_mask)
        moe_out, aux_loss, metrics = self.moe(self.norm_moe(h))
        self.last_aux_loss = aux_loss
        self.last_metrics = metrics
        return h + moe_out


class MoMGQE(nn.Module):
    """Mixed-precision Mixture-of-Experts language model.

    Shapes: ``input_ids`` ``[B, T]`` (long) -> ``logits`` ``[B, T, V]``.
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        context_length: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        rms_norm_eps: float,
        pad_token_id: Optional[int],
        rope: Optional[RoPE],
        embedding_kwargs: Dict[str, object],
        block_kwargs: Dict[str, object],
    ) -> None:
        """Assemble embedding, blocks, final norm, and untied head.

        Use :func:`build_model` rather than this constructor directly; the arguments are
        kept explicit so tests can build tiny variants without a full config.

        Args:
            vocab_size: Vocabulary ``V``.
            context_length: Maximum sequence length ``T``.
            d_model: Residual-stream width ``d``.
            n_layers: Number of transformer blocks.
            n_heads: Attention heads per block.
            d_ff: SwiGLU hidden width.
            rms_norm_eps: RMSNorm epsilon.
            pad_token_id: Row of the embedding that receives no gradient, if any.
            rope: Shared RoPE table or ``None``.
            embedding_kwargs: ``quantize``/``eps`` control for the embedding layer.
            block_kwargs: Per-block keyword arguments (attention + MoE settings).
        """
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.context_length = int(context_length)
        self.d_model = int(d_model)

        quantize_embedding = bool(embedding_kwargs.get("quantize", True))
        if quantize_embedding:
            self.tok_emb = QuantEmbedding(
                self.vocab_size,
                self.d_model,
                padding_idx=pad_token_id,
                eps=float(embedding_kwargs.get("eps", 1e-8)),
            )
        else:
            self.tok_emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=pad_token_id)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, n_heads, d_ff, rms_norm_eps=rms_norm_eps, rope=rope, **block_kwargs)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = RMSNorm(self.d_model, eps=rms_norm_eps)
        # Untied FP16 LM head: a plain nn.Linear whose FP32 latent weight runs under autocast.
        self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Give every linear a small truncated-normal init (docs/03 §10.3).

        The embedding keeps its own ``QuantEmbedding`` scheme, so only ``nn.Linear`` layers
        are touched here. A consistent, small init is required to be identical across the
        precision variants.

        Args:
            module: The submodule being initialized.
        """
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, mean=0.0, std=0.02, a=-0.04, b=0.04)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor | None = None
    ) -> Tuple[Tensor, Tensor, Dict[str, float]]:
        """Run the full model.

        Args:
            input_ids: Token ids ``[B, T]``.
            attention_mask: Optional additive causal mask ``[B, 1, T, T]``.

        Returns:
            ``(logits, aux_loss, metrics)``. ``logits`` is ``[B, T, V]``; ``aux_loss`` is the
            SUM of the per-layer load-balancing losses (the training loop applies the
            ``moe.aux_loss_coefficient`` weight, docs/05 §6.2); ``metrics`` averages the
            routing telemetry across layers (``share_precise`` and ``max_violation``).
        """
        if input_ids.size(-1) > self.context_length:
            raise ValueError(
                f"sequence length {input_ids.size(-1)} exceeds context_length "
                f"{self.context_length}"
            )
        h = self.tok_emb(input_ids)
        for block in self.blocks:
            h = block(h, attention_mask)
        logits = self.lm_head(self.ln_f(h))

        aux_loss = torch.stack([block.last_aux_loss for block in self.blocks]).sum()
        metrics = self._aggregate_metrics()
        return logits, aux_loss, metrics

    def _aggregate_metrics(self) -> Dict[str, float]:
        """Average the per-layer routing telemetry across blocks.

        Returns:
            A dict with ``share_precise`` and ``max_violation`` averaged over layers, plus
            ``num_layers`` for transparency. Empty when no block has run yet.
        """
        present = [b.last_metrics for b in self.blocks if b.last_metrics]
        if not present:
            return {}
        keys = ("share_precise", "max_violation", "aux_loss")
        metrics = {key: sum(m.get(key, 0.0) for m in present) / len(present) for key in keys}
        metrics["num_layers"] = float(len(self.blocks))
        return metrics


def build_model(cfg: RunConfig) -> MoMGQE:
    """Construct a :class:`MoMGQE` from a resolved run configuration.

    This is the mapping from every documented config field to the concrete layer arguments;
    it reads ``cfg.model``, ``cfg.moe`` and ``cfg.quantization`` and nothing else, so the
    precision variants A/B/C differ only through the values the schema already validates.

    Args:
        cfg: The resolved run configuration (call ``resolve_variant`` first for A/B/C).

    Returns:
        A freshly initialized model on the CPU (move it with ``.to(device)``).

    Raises:
        NotImplementedError: If ``model.positional_encoding`` is ``"learned_absolute"``; that
            path adds parameters and would change the memory accounting, so it is not part of
            the reference design (RoPE or no positional encoding are supported).
    """
    model_cfg = cfg.model
    moe_cfg = cfg.moe
    quant_cfg = cfg.quantization

    if model_cfg.positional_encoding == "learned_absolute":
        raise NotImplementedError(
            "learned_absolute positional encoding is not the reference path; use 'rope' or "
            "'none' so the A/B/C memory comparison is not confounded (docs/01 §7.5)."
        )
    rope: Optional[RoPE] = None
    if model_cfg.positional_encoding == "rope":
        rope = RoPE(
            head_dim=model_cfg.head_dim,
            max_seq_len=model_cfg.context_length,
            base=model_cfg.rope_base,
        )

    block_kwargs: Dict[str, object] = {
        "quantize_attention": quant_cfg.quantize_attention,
        "int8_eps": quant_cfg.int8_eps,
        "act_eps": quant_cfg.int8_eps,
        "moe_kwargs": {
            "precise_experts": moe_cfg.precise_experts,
            "ternary_experts": moe_cfg.ternary_experts,
            "top_k": moe_cfg.top_k,
            "router_input_dtype": moe_cfg.router_input_dtype,
            "aggregation_precision": moe_cfg.aggregation_precision,
            "ternary_eps": quant_cfg.ternary_eps,
            "int8_eps": quant_cfg.int8_eps,
            "act_eps": quant_cfg.int8_eps,
        },
    }

    return MoMGQE(
        vocab_size=model_cfg.vocab_size,
        context_length=model_cfg.context_length,
        d_model=model_cfg.d_model,
        n_layers=model_cfg.n_layers,
        n_heads=model_cfg.n_heads,
        d_ff=model_cfg.d_ff,
        rms_norm_eps=model_cfg.rms_norm_eps,
        pad_token_id=None,
        rope=rope,
        embedding_kwargs={
            "quantize": quant_cfg.quantize_embedding,
            "eps": quant_cfg.int8_eps,
        },
        block_kwargs=block_kwargs,
    )
