"""Quantization-aware training (QAT) primitives for MoMQGE.

This package holds the four-branch quantizer engine and the precision mixture of ``docs/04`` §14,
the quantized layers built on them, the invariants that MUST be asserted inside the training loop
(``docs/04`` §8.5), and the quantization telemetry of ``docs/03`` §11.1.

**Fake quantization provides no memory reduction and no speedup.** The latent FP32 master weights
stay resident, every quantized value is reconstructed on each forward pass, and the matmuls still
run on floating-point units (``docs/04`` §7.1). Results obtained with this package are *quality*
results; a memory or latency claim requires a packed representation plus kernels that consume it.

Bit accounting is deliberately absent from this package: a ternary symbol carries
``log2(3) ~= 1.585`` bits under the information-theoretic convention and occupies 2 bits under the
physical packed (INT2) convention, and the two conventions MUST NOT be mixed in one number.
"""

from __future__ import annotations

from .invariants import (
    assert_int2_uses_negative_tail,
    assert_int8_act_invariant,
    assert_int8_full_range,
    assert_int8_weight_invariant,
    assert_scales_finite_positive,
    assert_ternary_invariant,
    check_all_invariants,
    quantization_error,
    ternary_symbol_histogram,
)
from .layers import Int8Linear, PrecisionLinear, QuantEmbedding
from .ste import (
    PRECISION_CHOICES,
    PRECISION_COSTS_PHYSICAL,
    PRECISION_COSTS_THEORETICAL,
    UNIFORM_GRIDS,
    act_quant_int8,
    int8_act_scale,
    int8_weight_scale,
    int8_weight_ste,
    precision_branches,
    precision_mixture,
    ternary_scale,
    ternary_ste,
    uniform_weight_scale,
    uniform_weight_ste,
)
from .telemetry import (
    EXPECTED_GAUSSIAN_NONZERO_FRACTION,
    EXPECTED_GAUSSIAN_ZERO_FRACTION,
    int8_scale_stats,
    latent_weight_norm,
    step0_ternary_health,
    ternary_zero_fraction,
)

__all__ = [
    "EXPECTED_GAUSSIAN_NONZERO_FRACTION",
    "EXPECTED_GAUSSIAN_ZERO_FRACTION",
    "PRECISION_CHOICES",
    "PRECISION_COSTS_PHYSICAL",
    "PRECISION_COSTS_THEORETICAL",
    "UNIFORM_GRIDS",
    "Int8Linear",
    "PrecisionLinear",
    "QuantEmbedding",
    "act_quant_int8",
    "assert_int2_uses_negative_tail",
    "assert_int8_act_invariant",
    "assert_int8_full_range",
    "assert_int8_weight_invariant",
    "assert_scales_finite_positive",
    "assert_ternary_invariant",
    "check_all_invariants",
    "int8_act_scale",
    "int8_scale_stats",
    "int8_weight_scale",
    "int8_weight_ste",
    "latent_weight_norm",
    "precision_branches",
    "precision_mixture",
    "quantization_error",
    "step0_ternary_health",
    "ternary_scale",
    "ternary_ste",
    "ternary_symbol_histogram",
    "ternary_zero_fraction",
    "uniform_weight_scale",
    "uniform_weight_ste",
]
