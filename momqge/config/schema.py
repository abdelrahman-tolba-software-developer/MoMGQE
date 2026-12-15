"""Configuration schema for the MoMQGE reference implementation.

Every hyperparameter the reference implementation reads lives here, so that a run is
fully described by a single :class:`RunConfig` instance. docs/03 §11.2 requires the
*full resolved config* (every field, not just the overrides) in every checkpoint, and
docs/03 §11.4 requires it in the run manifest.

Symbolic shapes used in the docstrings below: ``B`` batch, ``T`` sequence length,
``N = B*T`` flattened tokens, ``L`` layers, ``d`` d_model, ``h`` heads, ``dh`` head
dimension, ``df`` d_ff, ``E`` experts, ``k`` top-k, ``V`` vocabulary.

Normative language follows docs/README.md §4: MUST / MUST NOT are requirements of the
reference design, SHOULD is strongly recommended (a deviation MUST be recorded in the
run config), MAY is ablation freedom, and HYPOTHESIS marks an unverified prediction.

Bit accounting always states its convention: information-theoretic
(``log2(3) ≈ 1.585`` bits per ternary symbol) or physical packed (INT2 = 2 bits per
ternary symbol). The two are different quantities and MUST NOT be mixed in one number.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import MISSING, Field, dataclass, field, fields, is_dataclass, replace
from typing import Any, Literal, TypeVar, get_args

from momqge.utils.logging import get_logger

__all__ = [
    "AmpDtype",
    "DataConfig",
    "LossScalingConfig",
    "ModelConfig",
    "MoEConfig",
    "OptimConfig",
    "PositionalEncoding",
    "Precision",
    "QuantConfig",
    "RunConfig",
    "ScheduleConfig",
    "TrainingConfig",
    "Variant",
    "resolve_variant",
]

_LOGGER = get_logger(__name__)

PositionalEncoding = Literal["rope", "learned_absolute", "none"]
Precision = Literal["fp16", "fp32"]
AmpDtype = Literal["fp16", "bf16", "fp32"]
Variant = Literal["A", "B", "C"]

# Bits per weight element of an INT8 expert. This is a *physical* number: INT8 storage
# really is 8 bits wide, unlike the 1.585-bit information-theoretic ternary figure.
_INT8_BITS: float = 8.0
# Bits per weight element of a four-bit expert (variant B's nominal precision).
_FOUR_BIT_BITS: float = 4.0

_T = TypeVar("_T")


def _field_map(cls: type) -> dict[str, Field[Any]]:
    """Return a ``name -> field`` mapping for a dataclass.

    Args:
        cls: A dataclass type.

    Returns:
        The declared fields keyed by name.
    """
    return {f.name: f for f in fields(cls)}


def _nested_dataclass_type(f: Field[Any]) -> type | None:
    """Return the dataclass type produced by a field's ``default_factory``.

    The schema deliberately avoids evaluating annotations at runtime (see
    :func:`_coerce_field_value`), so nested sections are discovered from their default
    factory instead.

    Args:
        f: A dataclass field.

    Returns:
        The nested dataclass type, or ``None`` when the field is not a nested section.
    """
    if f.default_factory is MISSING:
        return None
    probe = f.default_factory()
    if is_dataclass(probe) and not isinstance(probe, type):
        return type(probe)
    return None


def _is_tuple_field(f: Field[Any]) -> bool:
    """Return ``True`` when the field's declared default is a tuple.

    Args:
        f: A dataclass field.

    Returns:
        Whether incoming sequences MUST be converted to tuples for this field.
    """
    return f.default is not MISSING and isinstance(f.default, tuple)


def _coerce_scalar(default: Any, value: Any, dotted: str) -> Any:
    """Coerce one scalar to the type implied by its field default.

    Values loaded from YAML or from a dotted override are only loosely typed, so this
    rejects the mistakes that would otherwise surface as a confusing failure thousands
    of steps into a run (for example ``model.vocab_size="8000"``).

    Args:
        default: The field's declared default, used as the type witness.
        value: The incoming value.
        dotted: The dotted key path, used in error messages.

    Returns:
        The coerced value.

    Raises:
        ValueError: If the value cannot represent the declared type.
    """
    if default is MISSING or default is None:
        return value
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ValueError(f"config key '{dotted}' expects a boolean, got {value!r}")
        return value
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"config key '{dotted}' expects an int, got {value!r}")
        if isinstance(value, float):
            if not value.is_integer():
                raise ValueError(f"config key '{dotted}' expects an int, got {value!r}")
            return int(value)
        return value
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"config key '{dotted}' expects a float, got {value!r}")
        return float(value)
    if isinstance(default, str):
        if not isinstance(value, str):
            raise ValueError(f"config key '{dotted}' expects a string, got {value!r}")
        return value
    return value


def _coerce_field_value(f: Field[Any], value: Any, dotted: str) -> Any:
    """Coerce one incoming value for a single dataclass field.

    Args:
        f: The target dataclass field.
        value: The incoming value.
        dotted: The dotted key path, used in error messages.

    Returns:
        The coerced value: a nested dataclass instance, a tuple, or a scalar.

    Raises:
        ValueError: If the value cannot represent the declared field.
    """
    nested = _nested_dataclass_type(f)
    if nested is not None:
        if not isinstance(value, Mapping):
            raise ValueError(f"config key '{dotted}' expects a mapping, got {value!r}")
        return _build_dataclass(nested, value, prefix=dotted)
    if _is_tuple_field(f):
        defaults = f.default
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"config key '{dotted}' expects a sequence, got {value!r}")
        if len(value) != len(defaults):
            raise ValueError(
                f"config key '{dotted}' expects {len(defaults)} elements, got {len(value)}"
            )
        return tuple(
            _coerce_scalar(defaults[i], item, f"{dotted}[{i}]") for i, item in enumerate(value)
        )
    return _coerce_scalar(f.default, value, dotted)


def _build_dataclass(cls: type[_T], data: Mapping[str, Any], prefix: str = "") -> _T:
    """Instantiate a dataclass from a mapping, rejecting unknown keys.

    Unknown keys MUST raise rather than be silently dropped: a typo in a run config
    would otherwise change nothing and go unnoticed until the run is analysed.

    Args:
        cls: The dataclass type to build.
        data: The mapping of field names to values.
        prefix: The dotted path of ``cls`` within the root config.

    Returns:
        The constructed instance.

    Raises:
        ValueError: If ``data`` is not a mapping or contains an unknown key.
    """
    if not isinstance(data, Mapping):
        raise ValueError(f"config section '{prefix or cls.__name__}' expects a mapping")
    known = _field_map(cls)
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if key not in known:
            dotted = f"{prefix}.{key}" if prefix else str(key)
            raise ValueError(f"unknown config key: '{dotted}'")
        dotted = f"{prefix}.{key}" if prefix else str(key)
        kwargs[key] = _coerce_field_value(known[key], value, dotted)
    return cls(**kwargs)


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert a dataclass tree into JSON-serialisable primitives.

    Tuples become lists so that the result survives ``json.dumps`` and YAML round trips.

    Args:
        obj: A dataclass instance, sequence, mapping, or scalar.

    Returns:
        A structure built only from dicts, lists, strings, numbers, bools, and ``None``.
    """
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_jsonable(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(item) for item in obj]
    if isinstance(obj, Mapping):
        return {str(key): _to_jsonable(value) for key, value in obj.items()}
    return obj


@dataclass
class ModelConfig:
    """Backbone geometry of the decoder-only Transformer.

    Shapes: token ids ``[B, T]`` -> hidden states ``[B, T, d]`` -> logits ``[B, T, V]``.
    The block is pre-norm (docs/01 §3.4): ``h1 = h + Attn(RMSNorm(h))`` then
    ``h2 = h1 + MoE(RMSNorm(h1))``, with a final RMSNorm before the untied LM head.
    """

    n_layers: int = 4
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 512
    vocab_size: int = 8000
    context_length: int = 256
    rms_norm_eps: float = 1e-5
    positional_encoding: PositionalEncoding = "rope"
    rope_base: float = 10000.0
    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        """Validate the backbone geometry.

        Raises:
            ValueError: If the head split is not exact or weight tying is requested.
        """
        self._validate()

    @property
    def head_dim(self) -> int:
        """Return the per-head dimension ``dh = d // h``.

        Returns:
            ``d_model // n_heads``.
        """
        return self.d_model // self.n_heads

    def _validate(self) -> None:
        """Assert the invariants of this section.

        Raises:
            ValueError: If any invariant is violated.
        """
        if self.n_heads < 1:
            raise ValueError(f"model.n_heads MUST be >= 1, got {self.n_heads}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"model.d_model MUST be divisible by model.n_heads (no padding), got "
                f"d_model={self.d_model}, n_heads={self.n_heads}"
            )
        if self.tie_word_embeddings:
            raise ValueError(
                "model.tie_word_embeddings MUST be False: the embedding is INT8 fake-quant "
                "per row while the LM head is FP16, so a single matrix cannot serve both "
                "roles (docs/01 §9.1)"
            )
        if self.positional_encoding not in get_args(PositionalEncoding):
            raise ValueError(
                f"model.positional_encoding MUST be one of "
                f"{get_args(PositionalEncoding)}, got {self.positional_encoding!r}"
            )


@dataclass
class MoEConfig:
    """Expert inventory, router geometry and the learned-precision coefficients.

    v2 (MoMQGE-LP) makes precision a *learned* property, so the two-pool split of v1 is gone: there
    is one homogeneous inventory of ``num_experts`` identical experts, and a model-level
    :class:`~momqge.models.precision.PrecisionController` decides each one's bits. The router is an
    MLP ``d -> router_hidden -> router_hidden_2 -> E`` scoring ALL experts jointly, and top-``k``
    selection is global -- never one per group (docs/05 §13.1).

    Three coefficients weight the auxiliary terms alongside ``L_ce`` (docs/03 §14.4). They are
    recorded here rather than hard-coded because docs/03 §14.4 lists their values as *blocking
    decisions* still open to a sweep; the defaults below are placeholders chosen so that neither new
    term dominates ``L_ce ~= ln(V) ~= 9`` at step 0.
    """

    num_experts: int = 10
    top_k: int = 2
    router_hidden: int = 256
    router_hidden_2: int = 128
    router_precision: Precision = "fp16"
    aggregation_precision: Precision = "fp16"
    router_input_dtype: Precision = "fp32"
    capacity_factor: float | None = None
    balance_coefficient: float = 0.01
    z_coefficient: float = 1e-3
    budget_coefficient: float = 1e-4
    precision_temperature: float = 2.0
    precision_budget_target: float = 32.0
    precision_costs: tuple[float, ...] = (2.0, 2.0, 4.0, 8.0)

    def __post_init__(self) -> None:
        """Validate the expert inventory.

        Raises:
            ValueError: If any invariant is violated.
        """
        self._validate()

    def _validate(self) -> None:
        """Assert the invariants of this section.

        Raises:
            ValueError: If any invariant is violated.
        """
        if self.num_experts < 1:
            raise ValueError(f"moe.num_experts MUST be >= 1, got {self.num_experts}")
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError(
                f"moe.top_k MUST be in [1, moe.num_experts], got top_k={self.top_k}, "
                f"num_experts={self.num_experts}"
            )
        if self.router_hidden < 16 or self.router_hidden_2 < 16:
            raise ValueError(
                "moe.router_hidden and moe.router_hidden_2 MUST each be >= 16, got "
                f"{self.router_hidden} and {self.router_hidden_2}"
            )
        if self.precision_temperature <= 0:
            raise ValueError(
                f"moe.precision_temperature MUST be > 0, got {self.precision_temperature}"
            )
        if len(self.precision_costs) != 4:
            raise ValueError(
                "moe.precision_costs MUST hold one entry per precision "
                f"(ternary, int2, int4, int8), got {len(self.precision_costs)}"
            )
        if any(not isinstance(cost, (int, float)) for cost in self.precision_costs):
            raise ValueError(
                "moe.precision_costs MUST be four SCALARS, one per precision level. Precision is a "
                f"property of an expert, never of a token: got {self.precision_costs!r}"
            )
        if any(float(cost) <= 0 for cost in self.precision_costs):
            raise ValueError(
                f"every moe.precision_costs entry MUST be > 0, got {self.precision_costs}"
            )
        if self.precision_budget_target <= 0:
            raise ValueError(
                f"moe.precision_budget_target MUST be > 0, got {self.precision_budget_target}"
            )
        # docs/05 §13.6: the z-loss is a conditioner, not an objective. If it outweighs the
        # balancing term the router is optimized for flatness instead of for even load.
        if self.z_coefficient >= self.balance_coefficient:
            raise ValueError(
                "moe.z_coefficient MUST be < moe.balance_coefficient so the z-loss conditions the "
                f"logits rather than dominating the objective (got {self.z_coefficient} and "
                f"{self.balance_coefficient})"
            )
        if self.capacity_factor is not None and not self.capacity_factor > 0:
            raise ValueError(
                f"moe.capacity_factor MUST be > 0 when set, got {self.capacity_factor!r}"
            )
        for name, value, allowed in (
            ("router_precision", self.router_precision, Precision),
            ("aggregation_precision", self.aggregation_precision, Precision),
            ("router_input_dtype", self.router_input_dtype, Precision),
        ):
            if value not in get_args(allowed):
                raise ValueError(f"moe.{name} MUST be one of {get_args(allowed)}, got {value!r}")


@dataclass
class QuantConfig:
    """Quantizer configuration for the fake-quantization (STE) reference path.

    Fake quantization measures *quality under quantization*: the forward pass consumes
    quantized-then-dequantized values while FP32 latent master weights receive the
    gradients. It does NOT reduce resident memory and does NOT accelerate matmuls
    (docs/README.md §4, docs/04 §7.1).

    Bit conventions, which MUST NOT be mixed in one number: ``ternary_nominal_bits`` is
    the information-theoretic figure ``log2(3) ≈ 1.585``; ``ternary_packed_bits`` is the
    physical INT2 container width (2 bits).

    The uniform grids follow convention B of docs/04 §14.3: a ``b``-bit two's-complement range
    ``[-2**(b-1), 2**(b-1) - 1]``, so int2 is ``[-2, 1]`` and int4 is ``[-8, 7]``. A *symmetric*
    int2 grid ``[-1, 1]`` would be the ternary operator with a different name -- the exact silent
    degradation §14.3 warns about.
    """

    weight_int8: str = "symmetric_per_output_channel"
    activation_int8: str = "symmetric_per_token"
    ternary_scale: str = "absmean"
    training_mode: str = "fake_quant_ste"
    ternary_eps: float = 1e-5
    int8_eps: float = 1e-8
    uniform_eps: float = 1e-8
    int2_qmin: int = -2
    int2_qmax: int = 1
    int4_qmin: int = -8
    int4_qmax: int = 7
    int8_weight_qmin: int = -127
    int8_weight_qmax: int = 127
    int8_act_qmin: int = -128
    int8_act_qmax: int = 127
    quantize_embedding: bool = True
    quantize_attention: bool = True
    rounding_mode: str = "round_half_to_even"
    ternary_nominal_bits: float = 1.585
    ternary_packed_bits: int = 2

    def __post_init__(self) -> None:
        """Validate the quantizer settings.

        Raises:
            ValueError: If any invariant is violated.
        """
        self._validate()

    def _validate(self) -> None:
        """Assert the invariants of this section.

        Raises:
            ValueError: If any invariant is violated.
        """
        for qmin_name, qmax_name, qmin, qmax in (
            ("int2_qmin", "int2_qmax", self.int2_qmin, self.int2_qmax),
            ("int4_qmin", "int4_qmax", self.int4_qmin, self.int4_qmax),
            ("int8_weight_qmin", "int8_weight_qmax", self.int8_weight_qmin, self.int8_weight_qmax),
            ("int8_act_qmin", "int8_act_qmax", self.int8_act_qmin, self.int8_act_qmax),
        ):
            if qmin >= qmax:
                raise ValueError(
                    f"quantization.{qmin_name} MUST be < quantization.{qmax_name}, got "
                    f"[{qmin}, {qmax}]"
                )
            if qmin >= 0 or qmax <= 0:
                raise ValueError(
                    f"quantization.{qmin_name}/{qmax_name} MUST bracket zero, got "
                    f"[{qmin}, {qmax}]"
                )
        if self.ternary_eps <= 0:
            raise ValueError(f"quantization.ternary_eps MUST be > 0, got {self.ternary_eps}")
        if self.int8_eps <= 0:
            raise ValueError(f"quantization.int8_eps MUST be > 0, got {self.int8_eps}")
        if self.uniform_eps <= 0:
            raise ValueError(f"quantization.uniform_eps MUST be > 0, got {self.uniform_eps}")
        if self.ternary_nominal_bits <= 0:
            raise ValueError(
                f"quantization.ternary_nominal_bits MUST be > 0, got {self.ternary_nominal_bits}"
            )
        if self.ternary_packed_bits <= 0:
            raise ValueError(
                f"quantization.ternary_packed_bits MUST be > 0, got {self.ternary_packed_bits}"
            )


@dataclass
class OptimConfig:
    """AdamW optimizer settings, with a separate learning rate per parameter class.

    docs/03 §6.4: the optimizer updates the FP32 *latent* weight, never the quantized
    value, and optimizer states are FP32. docs/03 §6.5 and docs/04 §7: the learning rate
    MUST be swept per precision variant rather than assumed identical.

    docs/03 §14.6 fixes three groups, because the controller's ``alpha`` starts at zero and needs a
    much larger step than a weight to move a softmax at all: experts ``2e-4``, router ``1e-4``,
    precision ``5e-3``. ``lr`` is the schedule ENVELOPE that the warmup/cosine curve ramps and
    decays; each group multiplies it by ``own_rate / lr``, so the split survives every tick of the
    cosine schedule. ``lr`` keeps its v1 name and meaning so existing overrides still apply.
    ``precision_weight_decay`` MUST stay 0.0: weight decay on ``alpha`` pulls it toward
    zero, which is toward *uniform* precision, so the optimizer would fight the objective it is
    meant to serve.
    """

    optimizer: str = "adamw"
    lr: float = 6e-4
    expert_lr: float = 2e-4
    router_lr: float = 1e-4
    precision_lr: float = 5e-3
    min_lr_ratio: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1
    router_weight_decay: float = 0.01
    precision_weight_decay: float = 0.0
    grad_clip_max_norm: float = 1.0

    def __post_init__(self) -> None:
        """Validate the optimizer settings.

        Raises:
            ValueError: If any invariant is violated.
        """
        self._validate()

    def _validate(self) -> None:
        """Assert the invariants of this section.

        Raises:
            ValueError: If any invariant is violated.
        """
        if self.lr <= 0:
            raise ValueError(f"training.optim.lr MUST be > 0, got {self.lr}")
        for name in ("expert_lr", "router_lr", "precision_lr"):
            value = getattr(self, name)
            if value <= 0:
                raise ValueError(f"training.optim.{name} MUST be > 0, got {value}")
        if self.precision_weight_decay != 0.0:
            raise ValueError(
                "training.optim.precision_weight_decay MUST be 0.0: decay on alpha pulls it toward "
                f"a uniform precision distribution and cancels the budget objective (got "
                f"{self.precision_weight_decay})"
            )


@dataclass
class ScheduleConfig:
    """Learning-rate schedule settings (warmup then cosine decay, docs/03 §7)."""

    name: str = "warmup_then_cosine"
    warmup_steps: int = 1000
    total_steps: int = 122070

    def __post_init__(self) -> None:
        """Validate the schedule settings.

        Raises:
            ValueError: If any invariant is violated.
        """
        self._validate()

    def _validate(self) -> None:
        """Assert the invariants of this section.

        Raises:
            ValueError: If any invariant is violated.
        """
        if self.total_steps < 1:
            raise ValueError(f"training.schedule.total_steps MUST be >= 1, got {self.total_steps}")
        if self.warmup_steps < 0:
            raise ValueError(
                f"training.schedule.warmup_steps MUST be >= 0, got {self.warmup_steps}"
            )


@dataclass
class LossScalingConfig:
    """Dynamic loss scaling settings (docs/04 §4).

    Dynamic loss scaling is REQUIRED when ``training.amp_dtype`` is ``fp16``: FP16
    gradients flush to zero below ~5.96e-8, so the loss is scaled before ``backward``
    and the scale is adjusted from the overflow signal. BF16 does not need it.
    """

    enabled: bool = True
    init_scale: float = 65536.0
    growth_factor: float = 2.0
    backoff_factor: float = 0.5
    growth_interval: int = 2000

    def __post_init__(self) -> None:
        """Validate the loss-scaling settings.

        Raises:
            ValueError: If any invariant is violated.
        """
        self._validate()

    def _validate(self) -> None:
        """Assert the invariants of this section.

        Raises:
            ValueError: If any invariant is violated.
        """
        if self.init_scale <= 0:
            raise ValueError(f"training.loss_scaling.init_scale MUST be > 0, got {self.init_scale}")
        if self.growth_factor <= 1.0:
            raise ValueError(
                f"training.loss_scaling.growth_factor MUST be > 1, got {self.growth_factor}"
            )
        if not 0.0 < self.backoff_factor < 1.0:
            raise ValueError(
                "training.loss_scaling.backoff_factor MUST be in (0, 1), got "
                f"{self.backoff_factor}"
            )
        if self.growth_interval < 1:
            raise ValueError(
                "training.loss_scaling.growth_interval MUST be >= 1, got "
                f"{self.growth_interval}"
            )


@dataclass
class TrainingConfig:
    """Training-loop settings.

    Three different batch notions are kept distinct (docs/03 §4.2): the micro-batch ``B``
    is sequences per forward pass, the global batch is sequences per optimizer step, and
    the token batch is ``global_batch_size * seq_len``. Only the token batch is
    comparable across runs.
    """

    micro_batch_size: int = 32
    gradient_accumulation_steps: int = 1
    seq_len: int = 256
    max_steps: int = 122070
    eval_interval: int = 500
    log_interval: int = 1
    checkpoint_interval: int = 2000
    seed: int = 0
    amp_dtype: AmpDtype = "fp16"
    master_weight_dtype: Literal["fp32"] = "fp32"
    device: str = "auto"
    compile: bool = False
    output_dir: str = "artifacts/runs"
    optim: OptimConfig = field(default_factory=OptimConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    loss_scaling: LossScalingConfig = field(default_factory=LossScalingConfig)

    def __post_init__(self) -> None:
        """Validate the training settings.

        Raises:
            ValueError: If any invariant is violated.
        """
        self._validate()

    @property
    def global_batch_size(self) -> int:
        """Return the number of sequences per optimizer step.

        Returns:
            ``micro_batch_size * gradient_accumulation_steps``.
        """
        return self.micro_batch_size * self.gradient_accumulation_steps

    @property
    def tokens_per_step(self) -> int:
        """Return the token batch consumed by one optimizer step.

        Returns:
            ``global_batch_size * seq_len``.
        """
        return self.global_batch_size * self.seq_len

    def _validate(self) -> None:
        """Assert the invariants of this section.

        Raises:
            ValueError: If any invariant is violated.
        """
        if self.micro_batch_size < 1:
            raise ValueError(
                f"training.micro_batch_size MUST be >= 1, got {self.micro_batch_size}"
            )
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                "training.gradient_accumulation_steps MUST be >= 1, got "
                f"{self.gradient_accumulation_steps}"
            )
        if self.global_batch_size < 16:
            raise ValueError(
                f"training.global_batch_size MUST be >= 16 for adequate routing statistics "
                f"(docs/03 §4.5), got {self.global_batch_size}"
            )
        if self.amp_dtype not in get_args(AmpDtype):
            raise ValueError(
                f"training.amp_dtype MUST be one of {get_args(AmpDtype)}, got {self.amp_dtype!r}"
            )
        if self.master_weight_dtype != "fp32":
            raise ValueError(
                "training.master_weight_dtype MUST be 'fp32': QAT keeps FP32 latent master "
                f"weights and FP32 optimizer states (docs/03 §6.4), got "
                f"{self.master_weight_dtype!r}"
            )


@dataclass
class DataConfig:
    """Corpus, tokenizer, and dataset-artifact settings.

    Splits are by document, never by token (docs/03 §2.4). Exact-task examples are kept
    out of the packed general stream and interleaved at the batch level (docs/03 §3.3).
    """

    corpus: Literal["tinystories", "wikitext103", "custom"] = "tinystories"
    raw_corpus_path: str = "artifacts/raw"
    tokenizer_path: str = "artifacts/tokenizer/momqge_bpe.model"
    train_tokens_path: str = "artifacts/data/train_tokens.uint16.bin"
    val_tokens_path: str = "artifacts/data/val_tokens.uint16.bin"
    test_tokens_path: str = "artifacts/data/test_tokens.uint16.bin"
    exact_train_path: str = "artifacts/data/exact_train.bin"
    exact_val_path: str = "artifacts/data/exact_val.bin"
    meta_path: str = "artifacts/data/meta.json"
    split: tuple[float, float, float] = (0.98, 0.01, 0.01)
    split_seed: int = 1234
    exact_task_ratio: float = 0.15
    exact_num_train: int = 200000
    exact_num_val: int = 2000
    pad_token: str = "<pad>"
    bos_token: str = "<bos>"
    eos_token: str = "<eos>"
    vocab_size: int | None = None

    def __post_init__(self) -> None:
        """Validate the data settings.

        Raises:
            ValueError: If any invariant is violated.
        """
        self._validate()

    def _validate(self) -> None:
        """Assert the invariants of this section.

        Raises:
            ValueError: If any invariant is violated.
        """
        if self.corpus not in ("tinystories", "wikitext103", "custom"):
            raise ValueError(
                "data.corpus MUST be one of ('tinystories', 'wikitext103', 'custom'), got "
                f"{self.corpus!r}"
            )
        if len(self.split) != 3:
            raise ValueError(f"data.split MUST have 3 elements (train/val/test), got {self.split}")
        total = sum(self.split)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"data.split MUST sum to 1.0 within 1e-6, got {total}")
        if not 0.0 <= self.exact_task_ratio <= 1.0:
            raise ValueError(
                f"data.exact_task_ratio MUST be within [0, 1], got {self.exact_task_ratio}"
            )
        if self.vocab_size is not None and self.vocab_size < 1:
            raise ValueError(f"data.vocab_size MUST be >= 1 when set, got {self.vocab_size}")


@dataclass
class RunConfig:
    """The complete, resolved description of one training run.

    ``variant`` selects the expert inventory compared in the manuscript's memory-matched
    experiment: A = all-ternary, B = all-4-bit, C = MoMQGE mixed (docs/04 §9.3). Use
    :func:`resolve_variant` to apply the inventory that matches ``variant``.
    """

    run_id: str = "momqge-dev"
    variant: Variant = "C"
    seed: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)
    moe: MoEConfig = field(default_factory=MoEConfig)
    quantization: QuantConfig = field(default_factory=QuantConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def to_dict(self) -> dict[str, Any]:
        """Return the fully resolved config as nested, JSON-serialisable primitives.

        Tuples become lists so that the result survives ``json.dumps`` and a YAML round
        trip through :func:`momqge.config.loader.save_config` /
        :func:`momqge.config.loader.load_config`.

        Returns:
            Every field of every section, keyed by field name.
        """
        return _to_jsonable(self)

    def validate(self) -> None:
        """Re-assert every per-section invariant and the cross-field constraints.

        This is safe to call after mutating fields on an existing instance; the per-section
        checks are the same ones the constructors run.

        Raises:
            ValueError: If any invariant is violated. ``model.vocab_size`` MUST equal
                ``data.vocab_size`` whenever the tokenizer vocabulary is pinned, and
                ``training.max_steps`` MUST NOT exceed
                ``training.schedule.total_steps``.
        """
        self.model._validate()
        self.moe._validate()
        self.quantization._validate()
        self.training._validate()
        self.training.optim._validate()
        self.training.schedule._validate()
        self.training.loss_scaling._validate()
        self.data._validate()

        if self.variant not in get_args(Variant):
            raise ValueError(f"variant MUST be one of {get_args(Variant)}, got {self.variant!r}")

        if self.data.vocab_size is not None and self.data.vocab_size != self.model.vocab_size:
            raise ValueError(
                f"model.vocab_size ({self.model.vocab_size}) MUST equal data.vocab_size "
                f"({self.data.vocab_size}): a vocabulary mismatch invalidates the "
                "memory-matched comparison across variants A/B/C (docs/02 §12)"
            )
        if self.training.max_steps > self.training.schedule.total_steps:
            raise ValueError(
                f"training.max_steps ({self.training.max_steps}) MUST be <= "
                f"training.schedule.total_steps ({self.training.schedule.total_steps})"
            )

        if self.training.seq_len != self.model.context_length:
            _LOGGER.warning(
                "training.seq_len (%d) differs from model.context_length (%d); this is "
                "SHOULD-level guidance, not a requirement, but the deviation MUST be "
                "recorded in the run config (docs/01 §9)",
                self.training.seq_len,
                self.model.context_length,
            )
        if self.training.amp_dtype == "fp16" and not self.training.loss_scaling.enabled:
            _LOGGER.warning(
                "training.amp_dtype is 'fp16' but training.loss_scaling.enabled is False; "
                "FP16 gradients flush to zero below ~5.96e-8, so dynamic loss scaling is "
                "REQUIRED unless this is a deliberate ablation (docs/04 §4)"
            )


def resolve_variant(cfg: RunConfig) -> RunConfig:
    """Return a copy of cfg with the MoE expert inventory set for variant A/B/C.

    .. warning::
       Under v2 the bits-per-weight of an expert are LEARNED, so the three variants are no longer
       bit-matched by construction. The historical A/B/C arithmetic of docs/04 §9.3 --

           C (MoMQGE) : 2 INT8 + 8 ternary -> 2*8 + 8*2 = 32 bit-units
           A          : 16 ternary         -> 16*2 = 32 bit-units
           B          : 8 four-bit         -> 8*4  = 32 bit-units

       -- was a property of the *config*. It is now a property of a trained ``alpha``, and the only
       honest statement of it is measured: read ``precision_dist`` out of the finished run and
       compute the realized budget from it. These variants therefore differ in **expert count**
       only; report the realized bits alongside them, never the nominal ones.

      C (MoMQGE-LP): 10 experts, precision learned over {ternary, int2, int4, int8}
      A            : 16 experts
      B            : 8 experts

    Variant C is returned unchanged.

    Args:
        cfg: The configuration to resolve.

    Returns:
        A configuration whose MoE inventory matches ``cfg.variant``. For variant C this is
        ``cfg`` itself, unchanged.

    Raises:
        ValueError: If ``cfg.variant`` is not one of ``"A"``, ``"B"``, ``"C"``.
    """
    if cfg.variant == "C":
        return cfg
    if cfg.variant == "A":
        moe = replace(cfg.moe, num_experts=16)
    elif cfg.variant == "B":
        moe = replace(cfg.moe, num_experts=8)
    else:
        raise ValueError(f"variant MUST be one of {get_args(Variant)}, got {cfg.variant!r}")
    return replace(cfg, moe=moe)
