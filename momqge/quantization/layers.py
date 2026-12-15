"""Quantization-aware layers: :class:`PrecisionLinear`, :class:`Int8Linear`, :class:`QuantEmbedding`.

These are the quantized modules of the MoMQGE-LP precision map (``docs/04`` §8.4, §14): the
learned-precision expert layer, the INT8 attention projections, and the INT8 embedding table. Each
module keeps a **latent FP32 master weight** that the optimizer updates, and applies a fake quantizer
to it inside ``forward``.

**Fake quantization provides no memory reduction and no speedup.** ``module.weight`` stays an FP32
tensor of the full size, the quantized values are reconstructed on every forward pass, and the
matmul runs on floating-point units (``docs/04`` §7.1). A checkpoint of these modules holds the
latent weights, never the quantized values: a checkpoint of quantized values cannot be resumed
because the optimizer state refers to the latent weights (``docs/03`` §11.2).

Both linear classes expose a :attr:`precision` string so that a dispatcher can stay agnostic to
the bits in play, while the aggregator consumes a common FP16 output contract (``docs/05`` §8.6).

v1's dedicated ternary expert layer is deleted rather than retained as a special case.
``PrecisionLinear`` given a one-hot ``probs`` vector on the ternary slot reproduces it bit for bit --
invariant B7, locked by a ``torch.equal`` test -- so keeping both would leave two independent
definitions of one operator, and the byte-identity guarantee would depend on which one a caller
happened to import.

Biases are disabled everywhere in MoMQGE (``docs/01`` §8.2): passing ``bias=True`` raises
``ValueError``. The router is the single documented exception, and it is not quantized.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear, Module, Parameter

from .ste import (
    PRECISION_CHOICES,
    UNIFORM_GRIDS,
    _dequantized_int8_weight,
    act_quant_int8,
    int8_weight_scale,
    int8_weight_ste,
    precision_branches,
    precision_mixture,
    ternary_scale,
    uniform_weight_scale,
)

__all__ = ["Int8Linear", "PrecisionLinear", "QuantEmbedding"]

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


class PrecisionLinear(Linear):
    """Linear layer whose weight precision is a *runtime argument*, not a construction choice.

    This is the v2 (MoMQGE-LP) expert layer. It keeps one FP32 latent master weight and evaluates

    ``W_eff = sum_b P(b) * Q_b(W)``   for ``b`` in ``("ternary", "int2", "int4", "int8")``

    inside every forward pass, then runs ``F.linear(act_quant_int8(x), W_eff)``. The old ternary and
    INT8 expert pools were both special cases of it: passing a one-hot
    ``probs`` reproduces the corresponding single-level operator bit for bit (invariant B7), so
    nothing about the quantizers themselves changed.

    **It MUST subclass** ``nn.Linear``**, not** ``nn.Module``. ``MoMQGE._init_weights`` applies
    ``trunc_normal_(std=0.02)`` to every ``nn.Linear`` in the model, and docs/03 §10.3 requires that
    init scheme to be identical across precision variants. A plain ``Module`` with a hand-rolled
    ``normal_(0, 1/sqrt(in))`` would silently start the experts from a different distribution and
    break the v1 byte-identity guarantee the golden snapshot enforces.

    The activation quantizer is deliberately NOT one of the learned dimensions: it stays per-token
    INT8 for all four precisions (docs/04 §14.1), so ``probs`` changes only the weight path.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        *,
        ternary_eps: float = 1e-5,
        uniform_eps: float = 1e-8,
        act_eps: float = 1e-8,
    ) -> None:
        """Create a learned-precision linear layer.

        Args:
            in_features: Input width ``in``.
            out_features: Output width ``out``.
            bias: MUST be ``False``; ``True`` raises ``ValueError``.
            ternary_eps: Floor of the abs-mean ternary scale.
            uniform_eps: Floor of the per-output-channel uniform scales.
            act_eps: Floor of the per-token INT8 activation scale.

        Raises:
            ValueError: If ``bias`` is ``True``.
        """
        _reject_bias(bias, type(self).__name__)
        super().__init__(in_features, out_features, bias=False)
        self.ternary_eps = float(ternary_eps)
        self.uniform_eps = float(uniform_eps)
        self.act_eps = float(act_eps)
        # Telemetry-only: records the probability row the last forward consumed.
        self._last_probs: Tensor | None = None

    def forward(self, x: Tensor, probs: Tensor) -> Tensor:
        """Apply the precision-mixture fake-quantized linear map.

        Args:
            x: Input activations ``[N, in]``, ``[B, T, in]`` or any leading dimensions. Under
                autocast it is cast by ``F.linear`` exactly as an unquantized layer would be
                (``docs/04`` §5).
            probs: The expert's precision distribution ``[4]``, FP32, normally a softmax row so it
                sums to 1. A one-hot row selects a single level outright (hard mode).

        Returns:
            Output tensor ``[..., out]``, the same dtype contract as :class:`Int8Linear`'s.

        Raises:
            ValueError: If ``probs`` does not hold one entry per precision.
        """
        if probs.numel() != len(PRECISION_CHOICES):
            raise ValueError(
                f"probs MUST hold one entry per precision {PRECISION_CHOICES}, got {probs.numel()}"
            )
        self._last_probs = probs.detach().reshape(-1).clone()
        w_eff = precision_mixture(
            self.weight, probs, ternary_eps=self.ternary_eps, uniform_eps=self.uniform_eps
        )
        return F.linear(act_quant_int8(x, self.act_eps), w_eff)

    def branch_reports(self) -> list[tuple[str, Tensor, Tensor]]:
        """Return ``(name, dequantized_weight, scale)`` for each of the four branches.

        Invariant checks MUST consume these detached per-branch tables and never ``W_eff``: the
        mixture is a dense FP tensor that lies in no level set, so the level-set invariants fail on
        it by construction (docs/04 §14.5, §14.9).

        Returns:
            Four tuples in :data:`~momqge.quantization.ste.PRECISION_CHOICES` order. The ternary
            scale is 0-dim (per-tensor); the other three are ``[out, 1]`` (per-output-channel).
        """
        tables = precision_branches(
            self.weight, ternary_eps=self.ternary_eps, uniform_eps=self.uniform_eps
        )
        reports: list[tuple[str, Tensor, Tensor]] = [
            ("ternary", tables[0], ternary_scale(self.weight, self.ternary_eps))
        ]
        for index, name in enumerate(("int2", "int4", "int8"), start=1):
            qmin, qmax = UNIFORM_GRIDS[name]
            reports.append(
                (name, tables[index], uniform_weight_scale(self.weight, qmin, qmax, self.uniform_eps))
            )
        return reports

    def weight_scales(self) -> Tensor:
        """Stack the four branch scales into one ``[4, out, 1]`` tensor for telemetry.

        Returns:
            The per-branch scales, with the per-tensor ternary scale broadcast to the row shape.
        """
        rows = [
            scale.expand(self.out_features, 1) if scale.dim() == 0 else scale
            for _, _, scale in self.branch_reports()
        ]
        return torch.stack(rows, dim=0)

    def dequantized_weight(self, index: int | None = None) -> Tensor:
        """Return one branch's quantize-then-dequantized weight, or the effective mixture.

        Args:
            index: Branch index in ``0..3``. ``None`` returns the raw latent weight's ternary view,
                matching the method's meaning on the selected branch.

        Returns:
            The detached ``[out, in]`` FP32 table.
        """
        tables = precision_branches(
            self.weight, ternary_eps=self.ternary_eps, uniform_eps=self.uniform_eps
        )
        return tables[0 if index is None else int(index)]

    @property
    def precision(self) -> str:
        """Selected level name, or ``"soft"`` while the mixture is not one-hot.

        Returns:
            ``"unrouted"`` before the first forward, the level name when a one-hot ``probs`` was
            passed, and ``"soft"`` otherwise.
        """
        probs = self._last_probs
        if probs is None:
            return "unrouted"
        hits = int((probs > 0.5).sum().item())
        if hits != 1:
            return "soft"
        return PRECISION_CHOICES[int(probs.argmax().item())]

    def extra_repr(self) -> str:
        """Return a compact ``repr`` that records the quantizer configuration.

        Returns:
            A string describing the layer geometry and the three scale floors.
        """
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, bias=False, "
            f"precision=learned, ternary_eps={self.ternary_eps}, uniform_eps={self.uniform_eps}, "
            f"act_eps={self.act_eps}"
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
