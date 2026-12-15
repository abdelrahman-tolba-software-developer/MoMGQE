"""Quantization-aware layers: :class:`BitLinear`, :class:`Int8Linear`, :class:`QuantEmbedding`.

These are the three quantized modules of the MoMQGE precision map (``docs/04`` §8.4): ternary expert
weights, INT8 weights, and the INT8 embedding table. Each module keeps a **latent FP32 master
weight** that the optimizer updates, and applies a fake quantizer to it inside ``forward``.

**Fake quantization provides no memory reduction and no speedup.** ``module.weight`` stays an FP32
tensor of the full size, the quantized values are reconstructed on every forward pass, and the
matmul runs on floating-point units (``docs/04`` §7.1). A checkpoint of these modules holds the
latent weights, never the quantized values: a checkpoint of quantized values cannot be resumed
because the optimizer state refers to the latent weights (``docs/03`` §11.2).

Both linear classes expose a :attr:`precision` string so that a dispatcher can stay agnostic to
whether the selected experts are INT8 or ternary, while the aggregator consumes a common FP16 output
contract (``docs/05`` §8.6).

Biases are disabled everywhere in MoMQGE (``docs/01`` §8.2): passing ``bias=True`` raises
``ValueError``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear, Module, Parameter

from .ste import (
    _dequantized_int8_weight,
    _dequantized_ternary,
    act_quant_int8,
    int8_weight_scale,
    int8_weight_ste,
    ternary_scale,
    ternary_ste,
)

__all__ = ["BitLinear", "Int8Linear", "QuantEmbedding"]

# Standard deviation of the truncated-normal embedding initialization (docs/02 §13).
_EMBEDDING_INIT_STD: float = 0.02


def _reject_bias(bias: bool, class_name: str) -> None:
    """Raise if a caller asks for a bias, which MoMQGE disables everywhere.

    Args:
        bias: The requested bias flag.
        class_name: Name of the calling class, used in the error message.

    Raises:
        ValueError: If ``bias`` is truthy.
    """
    if bias:
        raise ValueError(
            f"{class_name} does not support bias=True: MoMQGE disables biases everywhere "
            "(docs/01 §8.2) so that every parameter has an explicit precision rule."
        )


class BitLinear(Linear):
    """Linear layer with ternary weights (abs-mean, per-tensor) and INT8 per-token activations.

    ``forward`` is ``F.linear(act_quant_int8(x), ternary_ste(self.weight))`` -- the same per-token
    INT8 activation quantizer is used by :class:`Int8Linear`, so weight precision stays the only
    difference between the two expert groups (``docs/01`` §8.3).

    The ternary symbol carries ``log2(3) ~= 1.585`` bits under the information-theoretic convention
    and 2 bits under the physical packed (INT2) convention. Neither is realised here: this layer
    stores an FP32 latent weight and **saves no memory and gains no speed**.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        ternary_eps: float = 1e-5,
        act_eps: float = 1e-8,
    ) -> None:
        """Create a ternary linear layer.

        Args:
            in_features: Input width ``in``.
            out_features: Output width ``out``.
            bias: MUST be ``False``; ``True`` raises ``ValueError``.
            ternary_eps: Floor of the abs-mean ternary scale ``alpha``.
            act_eps: Floor of the per-token INT8 activation scale.

        Raises:
            ValueError: If ``bias`` is ``True``.
        """
        _reject_bias(bias, type(self).__name__)
        super().__init__(in_features, out_features, bias=False)
        self.ternary_eps = float(ternary_eps)
        self.act_eps = float(act_eps)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the fake-quantized linear map.

        Args:
            x: Input activations ``[N, in]``, ``[B, T, in]`` or any leading dimensions. The dtype
                MUST match ``self.weight`` (FP32), or the call MUST happen inside an autocast
                region (``docs/04`` §5).

        Returns:
            Output tensor ``[..., out]``, the same dtype contract as the input.
        """
        return F.linear(act_quant_int8(x, self.act_eps), ternary_ste(self.weight, self.ternary_eps))

    def dequantized_weight(self) -> Tensor:
        """Return the quantize-then-dequantize weight **without** the STE trick.

        Used for invariant checking and for offline packing. It is the exact value ``forward``
        consumes, computed in the same way and from the same scale.

        Returns:
            The ``[out, in]`` tensor ``alpha * q`` with ``q`` in ``{-1, 0, +1}``, detached.
        """
        return _dequantized_ternary(self.weight, self.ternary_eps)

    @property
    def precision(self) -> str:
        """Precision metadata for a precision-agnostic dispatcher (``docs/05`` §8.6).

        Returns:
            The string ``"ternary"``.
        """
        return "ternary"

    def weight_scale(self) -> Tensor:
        """Return the current abs-mean ternary scale.

        Returns:
            The 0-dim tensor ``alpha`` derived from the current latent weight, detached.
        """
        return ternary_scale(self.weight, self.ternary_eps)

    def extra_repr(self) -> str:
        """Return a compact ``repr`` that records the quantizer configuration.

        Returns:
            A string describing the layer geometry and precision.
        """
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, bias=False, "
            f"precision=ternary, ternary_eps={self.ternary_eps}, act_eps={self.act_eps}"
        )


class Int8Linear(Linear):
    """Linear layer with INT8 weights (symmetric, per-output-channel) and INT8 activations.

    ``forward`` is ``F.linear(act_quant_int8(x), int8_weight_ste(self.weight))``. Weights use the
    symmetric grid ``[-127, 127]`` while activations use ``[-128, 127]``; that asymmetry is what the
    spec states (``docs/04`` §8.2/§8.3) and MUST NOT be "fixed".

    This layer stores an FP32 latent weight and **saves no memory and gains no speed**: the INT8
    values exist only inside the forward pass.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        weight_eps: float = 1e-8,
        act_eps: float = 1e-8,
    ) -> None:
        """Create an INT8 linear layer.

        Args:
            in_features: Input width ``in``.
            out_features: Output width ``out``.
            bias: MUST be ``False``; ``True`` raises ``ValueError``.
            weight_eps: Floor of the per-output-channel weight scale.
            act_eps: Floor of the per-token INT8 activation scale.

        Raises:
            ValueError: If ``bias`` is ``True``.
        """
        _reject_bias(bias, type(self).__name__)
        super().__init__(in_features, out_features, bias=False)
        self.weight_eps = float(weight_eps)
        self.act_eps = float(act_eps)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the fake-quantized linear map.

        Args:
            x: Input activations ``[N, in]``, ``[B, T, in]`` or any leading dimensions. The dtype
                MUST match ``self.weight`` (FP32), or the call MUST happen inside an autocast
                region (``docs/04`` §5).

        Returns:
            Output tensor ``[..., out]``, the same dtype contract as the input.
        """
        return F.linear(
            act_quant_int8(x, self.act_eps),
            int8_weight_ste(self.weight, self.weight_eps),
        )

    def dequantized_weight(self) -> Tensor:
        """Return the quantize-then-dequantize weight **without** the STE trick.

        Used for invariant checking and for offline packing. It is the exact value ``forward``
        consumes, computed in the same way and from the same scale.

        Returns:
            The ``[out, in]`` tensor ``s_j * q[j, i]`` with ``q`` in ``[-127, 127]``, detached.
        """
        return _dequantized_int8_weight(self.weight, self.weight_eps)

    @property
    def precision(self) -> str:
        """Precision metadata for a precision-agnostic dispatcher (``docs/05`` §8.6).

        Returns:
            The string ``"int8"``.
        """
        return "int8"

    def weight_scale(self) -> Tensor:
        """Return the current per-output-channel weight scale.

        Returns:
            The ``[out, 1]`` tensor ``s_j`` derived from the current latent weight, detached.
        """
        return int8_weight_scale(self.weight, self.weight_eps)

    def extra_repr(self) -> str:
        """Return a compact ``repr`` that records the quantizer configuration.

        Returns:
            A string describing the layer geometry and precision.
        """
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, bias=False, "
            f"precision=int8, weight_eps={self.weight_eps}, act_eps={self.act_eps}"
        )


class QuantEmbedding(Module):
    """Token embedding, INT8 fake-quantized per row and quantized **at lookup**.

    ``forward`` gathers the latent FP32 rows into ``[N, d]`` first and then applies the per-row
    symmetric INT8 quantizer ``s_i = max(max_j |row_i|, eps) / 127``,
    ``q = clip(round(row / s), -127, 127)`` to the gathered tensor (``docs/02`` §9.1, §9.3). Because
    the gather takes whole rows, the scale is computed over the full row, exactly as if the whole
    table had been quantized -- and because the STE is elementwise on the gathered tensor, the
    embedding gradients stay sparse: rows absent from ``input_ids`` keep an exactly zero gradient
    row (``docs/02`` §9, §14). PyTorch materialises that gradient as a dense ``[V, d]`` tensor; the
    quantizer never densifies it.

    The table is stored as an FP32 latent master weight, so this module **saves no memory and gains
    no speed**: the ``V * d`` INT8 values of the design exist only inside the forward pass.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: int | None = None,
        eps: float = 1e-8,
    ) -> None:
        """Create a fake-quantized embedding table.

        Args:
            num_embeddings: Vocabulary size ``V``.
            embedding_dim: Embedding width ``d``.
            padding_idx: Optional row that receives no gradient; its row is zeroed at
                initialization, following ``nn.Embedding``.
            eps: Floor of the per-row scale, so an all-zero row cannot produce a zero scale
                (``docs/02`` §9.5).

        Raises:
            ValueError: If ``num_embeddings`` or ``embedding_dim`` is not positive, or if
                ``padding_idx`` is out of range.
        """
        super().__init__()
        if num_embeddings <= 0 or embedding_dim <= 0:
            raise ValueError(
                "num_embeddings and embedding_dim MUST be positive, got "
                f"{num_embeddings} and {embedding_dim}"
            )
        if padding_idx is not None:
            if padding_idx < -num_embeddings or padding_idx >= num_embeddings:
                raise ValueError("padding_idx MUST be within [-num_embeddings, num_embeddings)")
            if padding_idx < 0:
                padding_idx += num_embeddings
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.padding_idx = padding_idx
        self.eps = float(eps)
        self.weight = Parameter(torch.empty(self.num_embeddings, self.embedding_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize the latent table with a truncated normal of std 0.02.

        The scale keeps per-row maxima predictable for the INT8 quantizer, so a heavy-tailed
        initialization MUST NOT be used (``docs/02`` §8.3). The scheme MUST be identical across
        precision variants (``docs/03`` §10.3). A ``padding_idx`` row is zeroed, following
        ``nn.Embedding``.
        """
        with torch.no_grad():
            torch.nn.init.trunc_normal_(
                self.weight,
                mean=0.0,
                std=_EMBEDDING_INIT_STD,
                a=-2.0 * _EMBEDDING_INIT_STD,
                b=2.0 * _EMBEDDING_INIT_STD,
            )
            if self.padding_idx is not None:
                self.weight[self.padding_idx].zero_()

    @property
    def weight(self) -> Parameter:
        """Return the latent FP32 master weight.

        This is the tensor the optimizer updates and the tensor a checkpoint MUST store
        (``docs/03`` §11.2). It is never overwritten with quantized values.

        Returns:
            The ``[V, d]`` :class:`torch.nn.Parameter`.

        Raises:
            AttributeError: If the parameter has not been created yet.
        """
        try:
            return self._parameters["weight"]
        except KeyError as exc:  # pragma: no cover - only reachable before __init__ completes.
            raise AttributeError("QuantEmbedding has no 'weight' parameter yet") from exc

    @weight.setter
    def weight(self, value: Tensor) -> None:
        """Reject plain-tensor assignment to the master weight.

        Assigning a :class:`torch.nn.Parameter` still works (it is routed to ``_parameters`` by
        ``nn.Module.__setattr__``); a bare tensor would silently break the optimizer.

        Args:
            value: The rejected value.

        Raises:
            TypeError: Always.
        """
        raise TypeError(
            "QuantEmbedding.weight is the latent FP32 master weight and MUST be an nn.Parameter; "
            "update it in place (for example with an optimizer step) instead of assigning a tensor."
        )

    def forward(self, input_ids: Tensor) -> Tensor:
        """Gather the rows for ``input_ids`` and fake-quantize them per row.

        Args:
            input_ids: Integer token ids of shape ``[...]`` (any leading dimensions).

        Returns:
            The fake-quantized embeddings ``[..., d]``, with the same dtype as ``self.weight``.
        """
        rows = F.embedding(input_ids, self.weight, self.padding_idx)
        flat = rows.reshape(-1, self.embedding_dim)
        quantized = int8_weight_ste(flat, self.eps)
        return quantized.reshape(rows.shape)

    def dequantized_weight(self) -> Tensor:
        """Return the whole table quantize-then-dequantized, without the STE trick.

        Returns:
            The ``[V, d]`` tensor ``s_i * q[i, j]`` with ``q`` in ``[-127, 127]``, detached.
        """
        return _dequantized_int8_weight(self.weight, self.eps)

    def weight_scale(self) -> Tensor:
        """Return the per-row INT8 scale of the whole table.

        Returns:
            The ``[V, 1]`` tensor ``s_i`` derived from the current latent weight, detached.
        """
        return int8_weight_scale(self.weight, self.eps)

    @property
    def precision(self) -> str:
        """Precision metadata, mirroring the linear layers.

        Returns:
            The string ``"int8"``.
        """
        return "int8"

    def extra_repr(self) -> str:
        """Return a compact ``repr`` that records the quantizer configuration.

        Returns:
            A string describing the table geometry and precision.
        """
        return (
            f"{self.num_embeddings}, {self.embedding_dim}, padding_idx={self.padding_idx}, "
            f"precision=int8, eps={self.eps}"
        )
