"""The MoMQGE decoder-only Transformer and its configuration-driven builder (docs/01 §3, §9).

One block is the pre-norm residual pair of docs/01 §3.4:

``h1 = h + Attn(RMSNorm(h))`` then ``h2 = h1 + MoE(RMSNorm(h1))``

so the residual stream stays in FP16 under autocast while each branch normalizes first. The
full model is the canonical stack: INT8 token embedding -> ``n_layers`` blocks -> final
RMSNorm -> untied FP16 LM head (docs/01 §9). Tying is structurally impossible here because
the embedding is INT8 and the head is FP16 (``model.tie_word_embeddings`` is rejected by the
schema).

:func:`build_model` is the single place that reads a :class:`~momqge.config.schema.RunConfig`
and turns every documented field into a concrete layer argument, so the model definition and
the configuration contract stay in one readable mapping.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn

from momqge.config.schema import RunConfig
from momqge.models.attention import CausalSelfAttention
from momqge.models.moe import LossTerms, MoELayer
from momqge.models.norm import RMSNorm
from momqge.models.precision import PrecisionController
from momqge.models.rope import RoPE
from momqge.quantization.layers import QuantEmbedding

__all__ = ["MoMQGE", "TransformerBlock", "build_model"]


class TransformerBlock(nn.Module):
    """Pre-norm attention + MoE residual block.

    Shapes: input ``[B, T, d_model]`` -> output ``[B, T, d_model]``. The block records its last MoE
    losses and routing telemetry on instance attributes so the model can aggregate them without
    threading extra return values through every ``forward``.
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
            int8_eps: INT8 weight scale floor for the attention projections.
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
        # Populated on every forward; read by the model to aggregate loss and telemetry. The metrics
        # are detached 0-dim tensors left on-device so a whole step costs one host transfer, not one
        # per value.
        self.last_losses: object = None
        self.last_metrics: Dict[str, Tensor] = {}

    def forward(
        self, x: Tensor, attention_mask: Tensor | None = None, precision_probs: Tensor | None = None
    ) -> Tensor:
        """Apply the two pre-norm residual sublayers.

        Args:
            x: Residual stream ``[B, T, d_model]``.
            attention_mask: Optional additive causal mask passed through to attention.
            precision_probs: The model-level ``[E, 4]`` precision table. Required; it is threaded
                down rather than read from a shared module so that the dependency is visible in the
                signature.

        Returns:
            The updated residual stream ``[B, T, d_model]``.

        Raises:
            ValueError: If ``precision_probs`` is omitted.
        """
        if precision_probs is None:
            raise ValueError(
                "TransformerBlock.forward requires precision_probs: the [E, 4] table from "
                "MoMQGE.precision.probabilities()"
            )
        # v1's byte-identical path: unchanged arithmetic, unchanged order of the two adds.
        h = x + self.attn(self.norm_attn(x), attention_mask)
        moe_out, losses, metrics = self.moe(self.norm_moe(h), precision_probs)
        self.last_losses = losses
        self.last_metrics = metrics
        return h + moe_out


class MoMQGE(nn.Module):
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
        precision_kwargs: Optional[Dict[str, object]] = None,
    ) -> None:
        """Assemble embedding, blocks, final norm, untied head and the precision controller.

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
            precision_kwargs: Keyword arguments for :class:`PrecisionController`; ``num_experts``
                is taken from the block kwargs so the two can never disagree.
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
        # ONE controller for the whole model, not one per block (docs/01 §13.6 decision D1): it holds
        # exactly `[E, 4]` learnable parameters and its `alpha` is initialized to zeros, which
        # `_init_weights` deliberately leaves alone because it only touches nn.Linear instances.
        moe_kwargs = block_kwargs.get("moe_kwargs") or {}
        num_experts = int(moe_kwargs.get("num_experts", 10))
        self.precision = PrecisionController(num_experts, **(precision_kwargs or {}))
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
    ) -> Tuple[Tensor, LossTerms, Dict[str, float]]:
        """Run the full model.

        Args:
            input_ids: Token ids ``[B, T]``.
            attention_mask: Optional additive causal mask ``[B, 1, T, T]``.

        Returns:
            ``(logits, losses, metrics)``. ``logits`` is ``[B, T, V]``; ``losses`` is the
            :class:`LossTerms` triple of UNWEIGHTED ``balance`` (summed over layers), ``z``
            (averaged over layers) and ``budget`` (taken once from the model-level controller);
            ``metrics`` averages the routing telemetry across layers and adds the controller's own.

            The return stays a 3-tuple so :mod:`momqge.inference` and every existing caller can keep
            unpacking ``logits, _, _ = model(ids)``.
        """
        if input_ids.size(-1) > self.context_length:
            raise ValueError(
                f"sequence length {input_ids.size(-1)} exceeds context_length "
                f"{self.context_length}"
            )
        # ONE softmax over `alpha` per step, reused by every layer: the controller is model-level, so
        # recomputing it per block would be wasted work and would let a block see a stale table.
        probs = self.precision.probabilities()
        h = self.tok_emb(input_ids)
        for block in self.blocks:
            h = block(h, attention_mask, probs)
        logits = self.lm_head(self.ln_f(h))

        losses = LossTerms(
            balance=torch.stack([b.last_losses.balance for b in self.blocks]).sum(),
            # Averaged, not summed: `lambda_z` is then depth-independent (docs/05 §13.6 is silent).
            z=torch.stack([b.last_losses.z for b in self.blocks]).mean(),
            budget=self.precision.budget_loss(),
        )
        metrics = self._aggregate_metrics()
        return logits, losses, metrics

    def _aggregate_metrics(self) -> Dict[str, float]:
        """Average the per-layer routing telemetry across blocks, then add the controller's.

        Returns:
            Layer-averaged ``max_violation``, ``balance`` (the uniform-load reference),
            ``balance_loss``, ``z``, ``share_high_precision`` and ``topk_gate_mean``, plus the
            controller's own ``metrics()`` and ``num_layers``. ``aux_loss`` aliases ``balance_loss``
            so v1's telemetry dashboards keep plotting (docs/05 §9). Empty when no block has run yet.

        Every value crosses to the host ONCE. Each block contributes its per-layer telemetry as
        detached 0-dim tensors; those are stacked into a single tensor, moved in one transfer, and
        only then unpacked into floats. Calling ``.item()`` per value would synchronize the host
        roughly thirty times per step and serialize the CPU against the device queue.
        """
        present = [b.last_metrics for b in self.blocks if b.last_metrics]
        if not present:
            return {}
        keys = sorted(present[0])
        # One host transfer for the whole bundle, instead of one per key per layer. The stack is
        # [key, layer], so the mean is taken along the layer axis BEFORE `.tolist()`: calling
        # `.tolist()` on the 2-D quotient would hand back a list of lists per key.
        bundle = torch.stack([torch.stack([m[key].reshape(()) for m in present]) for key in keys])
        means = bundle.float().mean(dim=1).tolist()
        metrics: Dict[str, float] = {key: value for key, value in zip(keys, means)}
        metrics["aux_loss"] = metrics["balance_loss"]
        metrics["num_layers"] = float(len(self.blocks))
        metrics.update(self.precision.metrics())
        return metrics


def build_model(cfg: RunConfig) -> MoMQGE:
    """Construct a :class:`MoMQGE` from a resolved run configuration.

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
            "num_experts": moe_cfg.num_experts,
            "top_k": moe_cfg.top_k,
            "router_hidden": moe_cfg.router_hidden,
            "router_hidden_2": moe_cfg.router_hidden_2,
            "router_input_dtype": moe_cfg.router_input_dtype,
            "aggregation_precision": moe_cfg.aggregation_precision,
            "ternary_eps": quant_cfg.ternary_eps,
            "uniform_eps": quant_cfg.uniform_eps,
            "act_eps": quant_cfg.int8_eps,
        },
    }

    return MoMQGE(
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
        precision_kwargs={
            "temperature": moe_cfg.precision_temperature,
            "budget_target": moe_cfg.precision_budget_target,
            "costs": moe_cfg.precision_costs,
        },
    )
