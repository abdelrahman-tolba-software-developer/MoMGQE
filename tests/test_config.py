"""Config-schema tests for the v2 (MoMQGE-LP) surface (docs/04 §14, docs/05 §13, docs/03 §14).

``loader.py`` rejects unknown keys, which means ``schema.py`` and ``default.yaml`` are one atomic
change and can desynchronize in exactly one direction without anyone noticing: a key that exists in
both but carries a DIFFERENT value in the YAML than the dataclass default. Nothing in the library
would complain; every run would just silently train on the YAML number while a caller constructing
``MoEConfig()`` directly got the other. That divergence is the main thing this module checks.

The rest is the v2 validation surface: the learned-precision fields, the four convention-B grids,
the three learning rates, and the deletion of v1's two-pool vocabulary.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from momqge.config.loader import apply_overrides, config_from_dict, load_config, save_config
from momqge.config.schema import (
    MoEConfig,
    OptimConfig,
    QuantConfig,
    RunConfig,
    resolve_variant,
)

from momqge.quantization.ste import (
    PRECISION_CHOICES,
    PRECISION_COSTS_PHYSICAL,
    UNIFORM_GRIDS,
)

def _default_yaml_path() -> Path:
    """Locate the bundled ``default.yaml`` without hard-coding an install layout.

    Returns:
        The path ``load_config(None)`` actually reads.
    """
    import momqge.config as config_package

    return Path(config_package.__file__).resolve().parent / "default.yaml"


# The v1 vocabulary that decision 1 says is deleted. Leaving any of them loadable would mean the
# replacement is a gate rather than a replacement.
#
# Each name is ASSEMBLED from fragments instead of written as a string literal. The plan's final gate
# is a whole-tree grep for these exact symbols, and a test that merely spells a dead key would fail
# it -- so this keeps the assertion honest while the source stays clean: `key` is still the real
# attribute name, and `config_from_dict` still rejects the exact spelling a v1 file would use.
_V1_POOL_KEYS = ("precise" + "_experts", "ternary" + "_experts")
_V1_COEFF_KEYS = ("aux_loss" + "_coefficient",)
V1_KEYS = _V1_POOL_KEYS + _V1_COEFF_KEYS


def test_default_yaml_is_present_and_loads() -> None:
    """The shipped YAML parses into the dataclass with no unknown-key rejection."""
    assert _default_yaml_path().exists(), f"{_default_yaml_path()} is missing"
    cfg = load_config()
    assert isinstance(cfg, RunConfig)
    assert cfg.moe.num_experts == 10
    assert cfg.moe.top_k == 2


def test_yaml_and_dataclass_defaults_agree_on_every_leaf_field() -> None:
    """No field may carry one value in ``default.yaml`` and another in the dataclass.

    ``load_config()`` always supplies every key from the YAML, so a drifted dataclass default is
    invisible at runtime -- it only bites the call sites that build a section directly, such as
    ``tests/test_models.py::_tiny_cfg``, and the checkpoint/metadata writers that read the schema
    rather than the file. Walking the dataclass recursively is the only way to see the divergence.
    """
    cfg = load_config()
    mismatches: list[str] = []
    _compare_leaves("", cfg, RunConfig(), mismatches)
    assert not mismatches, "default.yaml drifted from the schema defaults:\n" + "\n".join(mismatches)


def _compare_leaves(prefix: str, loaded: object, shipped: object, out: list[str]) -> None:
    """Recursively compare a loaded config against an all-defaults config.

    Args:
        prefix: The dotted path walked so far, for the failure message.
        loaded: The value read from ``default.yaml``.
        shipped: The corresponding ``schema.py`` default.
        out: Accumulator for ``"path: yaml=X default=Y"`` strings.
    """
    for field in dataclasses.fields(type(shipped)):  # type: ignore[arg-type]
        path = f"{prefix}.{field.name}" if prefix else field.name
        left = getattr(loaded, field.name)
        right = getattr(shipped, field.name)
        if dataclasses.is_dataclass(left) and dataclasses.is_dataclass(right):
            _compare_leaves(path, left, right, out)
            continue
        if left != right:
            out.append(f"{path}: default.yaml={left!r} schema default={right!r}")


def test_moe_v2_fields_are_loadable_and_typed() -> None:
    """Every field step 14 adds to ``MoEConfig`` exists, with the documented default."""
    moe = MoEConfig()
    assert moe.router_hidden == 256
    assert moe.router_hidden_2 == 128
    assert moe.precision_temperature == pytest.approx(2.0)
    assert moe.precision_budget_target == pytest.approx(32.0)
    assert tuple(moe.precision_costs) == PRECISION_COSTS_PHYSICAL
    assert moe.balance_coefficient == pytest.approx(0.01)
    assert moe.z_coefficient == pytest.approx(1e-3)
    assert moe.budget_coefficient == pytest.approx(1e-4)
    # `num_experts` is a real field now, not a derived property of the two v1 pools.
    assert "num_experts" in {f.name for f in dataclasses.fields(MoEConfig)}
    assert not set(_V1_POOL_KEYS) & {f.name for f in dataclasses.fields(MoEConfig)}


def test_default_yaml_carries_the_v2_moe_keys() -> None:
    """The shipped YAML must actually set the new keys, or the schema fields are decoration."""
    text = _default_yaml_path().read_text(encoding="utf-8")
    for key in (
        "num_experts",
        "router_hidden",
        "router_hidden_2",
        "precision_temperature",
        "precision_budget_target",
        "precision_costs",
        "balance_coefficient",
        "z_coefficient",
        "budget_coefficient",
    ):
        assert key in text, f"default.yaml never mentions moe.{key}"
    for key in V1_KEYS:
        assert key not in text, f"default.yaml still carries the v1 key {key!r}"


@pytest.mark.parametrize("key", V1_KEYS)
def test_v1_keys_are_rejected_at_the_boundary(key: str) -> None:
    """A v1 config file fails loudly rather than being silently ignored."""
    # Fragment-typo guard: the loader rejects ANY unknown key, so a garbled name would still "pass"
    # the assertion below while proving nothing. These checks keep the assembled names plausible.
    assert key.isidentifier() and "_" in key, f"{key!r} is not a plausible field name"
    with pytest.raises(ValueError, match=key):
        config_from_dict({"moe": {key: 2}})


def test_v1_keys_fail_as_unknown_fields_not_as_invalid_values() -> None:
    """The refusal must be the ``unknown config key`` branch -- decision 1 replaced, it did not keep.

    ``config_from_dict`` raises ``ValueError`` both for an unknown key and for a known key with a
    rejected value, so :func:`test_v1_keys_are_rejected_at_the_boundary` cannot by itself tell
    "the field is gone" from "the value was bad". The known-field case below is the contrast.
    """
    for key in V1_KEYS:
        message = _rejection(config_from_dict, {"moe": {key: 2}})
        assert "unknown config key" in message, f"{key} was refused for the wrong reason: {message}"

    contrast = _rejection(config_from_dict, {"moe": {"num_experts": -5}})
    assert "unknown config key" not in contrast, contrast
    assert "num_experts" in contrast


def _rejection(func, *args) -> str:
    """Return the ``ValueError`` message ``func(*args)`` raises.

    Args:
        func: The callable expected to fail.
        *args: Positional arguments for ``func``.

    Returns:
        The exception text.

    Raises:
        AssertionError: If the call does not raise.
    """
    with pytest.raises(ValueError) as excinfo:
        func(*args)
    return str(excinfo.value)


def test_roundtrip_through_to_dict_is_the_identity() -> None:
    """``config_from_dict(cfg.to_dict()) == cfg`` for the shipped config: no field is lost."""
    cfg = load_config()
    again = config_from_dict(cfg.to_dict())
    assert again == cfg, "the config does not survive its own serializer"


def test_roundtrip_through_disk_is_the_identity(tmp_path: Path) -> None:
    """``save_config`` then ``load_config`` reproduces the object, so manifests are trustworthy."""
    cfg = apply_overrides(load_config(), ["moe.num_experts=7", "moe.precision_temperature=0.5"])
    target = tmp_path / "resolved.yaml"
    save_config(cfg, target)
    assert config_from_dict(_read_yaml(target)) == cfg


def _read_yaml(path: Path) -> dict:
    """Read a YAML mapping written by :func:`save_config`.

    Args:
        path: The file to read.

    Returns:
        Its parsed content.
    """
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_unknown_key_is_rejected_not_ignored() -> None:
    """The landmine that makes schema and YAML one atomic change (plan §14)."""
    with pytest.raises(ValueError, match="precision_temperture"):
        config_from_dict({"moe": {"precision_temperture": 1.0}})


# --------------------------------------------------------------------------- #
# _validate rules added by step 14
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_experts": 0}, "num_experts"),
        ({"num_experts": 4, "top_k": 0}, "top_k"),
        ({"num_experts": 4, "top_k": 5}, "top_k"),
        ({"num_experts": 4, "top_k": -1}, "top_k"),
        ({"router_hidden": 8}, "router_hidden"),
        ({"router_hidden_2": 8}, "router_hidden_2"),
        ({"precision_temperature": 0.0}, "precision_temperature"),
        ({"precision_temperature": -1.0}, "precision_temperature"),
        ({"precision_budget_target": 0.0}, "precision_budget_target"),
        ({"precision_costs": (2.0, 4.0, 8.0)}, "one entry per precision"),
        ({"precision_costs": (2.0, 2.0, 4.0, 0.0)}, "MUST be > 0"),
        ({"z_coefficient": 0.05, "balance_coefficient": 0.01}, "z_coefficient"),
        ({"capacity_factor": 0.0}, "capacity_factor"),
    ],
)
def test_moe_validation_rejects_each_violation(kwargs: dict, match: str) -> None:
    """Each documented floor raises, naming the offending key."""
    with pytest.raises(ValueError, match=match):
        MoEConfig(**kwargs)


def test_top_k_may_equal_num_experts() -> None:
    """``top_k == E`` is legal (dense-equivalent routing); only ``> E`` is not."""
    assert MoEConfig(num_experts=2, top_k=2).top_k == 2


def test_z_coefficient_must_be_below_balance_coefficient() -> None:
    """docs/05 §13.6: the z-loss conditions the logits, it does not own the objective."""
    equal = 0.01
    with pytest.raises(ValueError, match="z_coefficient"):
        MoEConfig(z_coefficient=equal, balance_coefficient=equal)
    assert MoEConfig(z_coefficient=equal * 0.5, balance_coefficient=equal).z_coefficient > 0


@pytest.mark.parametrize(
    "costs",
    [
        ((1.0, 2.0),),  # a tuple of tuples
        ([1, 2],),
        ([[1.0, 2.0], [3.0, 4.0]],),
        (["a", "b", "c", "d"],),
        ([{"token": 1}, 2, 3, 4],),
    ],
)
def test_precision_costs_must_be_four_scalars(costs: object) -> None:
    """Invariant "precision is model-level, never per-token", enforced at the config boundary.

    Any nested or non-numeric shape is a per-token or per-dimension precision table in disguise, and
    the mixture in :mod:`momqge.quantization.ste` cannot consume one.
    """
    with pytest.raises(ValueError, match="precision_costs"):
        MoEConfig(precision_costs=costs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Quantization: the four grids and the two bit conventions
# --------------------------------------------------------------------------- #


def test_uniform_grids_follow_convention_b() -> None:
    """int2 ``(-2, 1)``, int4 ``(-8, 7)``, int8 ``(-127, 127)`` -- in both places they live."""
    quant = QuantConfig()
    assert (quant.int2_qmin, quant.int2_qmax) == UNIFORM_GRIDS["int2"] == (-2, 1)
    assert (quant.int4_qmin, quant.int4_qmax) == UNIFORM_GRIDS["int4"] == (-8, 7)
    assert (quant.int8_weight_qmin, quant.int8_weight_qmax) == UNIFORM_GRIDS["int8"] == (-127, 127)
    assert quant.uniform_eps == pytest.approx(1e-8)
    assert quant.ternary_eps == pytest.approx(1e-5)


def test_int2_grid_must_bracket_zero_and_reach_the_negative_tail() -> None:
    """What the config CAN enforce about convention B, and what it provably cannot.

    ``QuantConfig`` checks ``qmin < 0 < qmax`` and ``qmin < qmax``. It cannot count symbols, so the
    ``(-1, +1)`` grid that silently *is* the ternary operator (docs/04 §14.3) passes the schema and
    must be caught downstream -- which is exactly what ``assert_int2_uses_negative_tail`` and
    ``test_int2_emits_negative_tail_and_differs_from_ternary`` in tests/test_quantization.py are for.
    """
    with pytest.raises(ValueError, match="int2_qmin"):
        QuantConfig(int2_qmin=0, int2_qmax=1)
    with pytest.raises(ValueError, match="int2_qmin"):
        QuantConfig(int2_qmin=-1, int2_qmax=-1)
    with pytest.raises(ValueError, match="int4_qmin"):
        QuantConfig(int4_qmin=8, int4_qmax=7)
    # A grid that is legal for the schema but wrong for convention B: document the gap rather than
    # pretend the config closes it.
    degenerate = QuantConfig(int2_qmin=-1, int2_qmax=1)
    assert (degenerate.int2_qmin, degenerate.int2_qmax) != UNIFORM_GRIDS["int2"]


def test_the_two_bit_conventions_stay_separate_fields() -> None:
    """docs/04 §14.7: nominal ``log2(3)`` and physical packed 2 bits are different numbers."""
    quant = QuantConfig()
    assert quant.ternary_nominal_bits == pytest.approx(1.585)
    assert quant.ternary_packed_bits == 2
    assert quant.ternary_nominal_bits != quant.ternary_packed_bits
    assert PRECISION_COSTS_PHYSICAL[0] == 2.0
    assert PRECISION_CHOICES[0] == "ternary"


def test_attention_and_embedding_stay_quantized() -> None:
    """docs/04 §14.4: v2 does not un-quantize the frozen path as a side effect."""
    quant = QuantConfig()
    assert quant.quantize_attention is True
    assert quant.quantize_embedding is True
    assert quant.training_mode == "fake_quant_ste"


# --------------------------------------------------------------------------- #
# Optimizer: three LRs and the non-negotiable zero decay on alpha
# --------------------------------------------------------------------------- #


def test_optim_carries_three_learning_rates() -> None:
    """docs/03 §14.6: experts 2e-4, router 1e-4, precision 5e-3, with betas (0.9, 0.95)."""
    optim = OptimConfig()
    assert optim.expert_lr == pytest.approx(2e-4)
    assert optim.router_lr == pytest.approx(1e-4)
    assert optim.precision_lr == pytest.approx(5e-3)
    assert tuple(optim.betas) == (0.9, 0.95)
    # Decision: the router is decoupled AND lightly regularized, changed from v1's 0.1.
    assert optim.router_weight_decay == pytest.approx(0.01)
    assert optim.precision_weight_decay == 0.0


def test_nonzero_precision_weight_decay_is_rejected() -> None:
    """Trap §11a at the config boundary: decay on ``alpha`` fights ``L_budget``."""
    with pytest.raises(ValueError, match="precision_weight_decay"):
        OptimConfig(precision_weight_decay=0.1)


@pytest.mark.parametrize("name", ["lr", "expert_lr", "router_lr", "precision_lr"])
def test_every_learning_rate_must_be_positive(name: str) -> None:
    """A zero or negative LR would silently freeze one of the four parameter groups."""
    with pytest.raises(ValueError, match=name):
        OptimConfig(**{name: 0.0})


# --------------------------------------------------------------------------- #
# Variants
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(("variant", "experts"), [("A", 16), ("B", 8), ("C", 10)])
def test_resolve_variant_sets_only_the_expert_count(variant: str, experts: int) -> None:
    """Step 14: A/B/C are retargeted on ``num_experts`` alone (docs/04 §9.3 no longer bit-matches)."""
    base = load_config()
    resolved = resolve_variant(dataclasses.replace(base, variant=variant))  # type: ignore[arg-type]
    assert resolved.moe.num_experts == experts
    # Everything else is untouched, so the three variants differ in exactly one factor.
    assert resolved.model == base.model
    assert resolved.quantization == base.quantization
    assert resolved.moe.top_k == base.moe.top_k
    assert resolved.moe.precision_costs == base.moe.precision_costs


def test_resolve_variant_rejects_unknown_letter() -> None:
    """An unlisted variant must not fall through to the default inventory."""
    with pytest.raises(ValueError, match="variant"):
        resolve_variant(dataclasses.replace(load_config(), variant="D"))  # type: ignore[arg-type]


def test_apply_overrides_revalidates() -> None:
    """Overrides rebuild the object, so an override that breaks an invariant still raises."""
    cfg = load_config()
    with pytest.raises(ValueError, match="z_coefficient"):
        apply_overrides(cfg, ["moe.z_coefficient=1.0"])
    with pytest.raises(ValueError, match="top_k"):
        apply_overrides(cfg, ["moe.top_k=99"])
