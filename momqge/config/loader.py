"""Configuration loading, overriding, and persistence for MoMGQE.

Three entry points cover the whole lifecycle of a run configuration:

* :func:`load_config` reads a YAML file (or the bundled ``default.yaml``) and applies
  dotted ``key.subkey=value`` overrides;
* :func:`apply_overrides` applies the same override syntax to an existing
  :class:`~momgqe.config.schema.RunConfig`;
* :func:`save_config` writes the **fully resolved** config back out, because docs/03
  §11.2 requires every field — not just the overrides — in a checkpoint.

Unknown keys MUST raise :class:`ValueError` naming the offending key. A silently ignored
typo in a run config is worse than a failed load, because it changes nothing and is only
discovered when the run is analysed.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from momgqe.config.schema import (
    RunConfig,
    _build_dataclass,
    _field_map,
    _nested_dataclass_type,
)

__all__ = ["apply_overrides", "config_from_dict", "load_config", "save_config"]

_DEFAULT_CONFIG_NAME = "default.yaml"

# PyYAML implements YAML 1.1, whose float resolver requires a '.' in the mantissa, so
# ``1e-3`` loads as the *string* ``"1e-3"``. Dotted overrides such as
# ``training.optim.lr=1e-3`` are common enough that this shim is worth having; it only
# matches scientific notation, which no legitimate string value in this schema uses.
_SCIENTIFIC_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)[eE][+-]?\d+$")


def _read_default_config_text() -> str:
    """Return the text of the bundled ``default.yaml``.

    Returns:
        The YAML text shipped inside the ``momgqe.config`` package.
    """
    try:
        resource = resources.files("momgqe.config").joinpath(_DEFAULT_CONFIG_NAME)
        return str(resource.read_text(encoding="utf-8"))
    except (AttributeError, ModuleNotFoundError, TypeError):
        return Path(__file__).with_name(_DEFAULT_CONFIG_NAME).read_text(encoding="utf-8")


def _parse_override_value(raw: str) -> Any:
    """Parse one override value with :func:`yaml.safe_load`.

    Args:
        raw: The text to the right of the first ``=``.

    Returns:
        The parsed value: int, float, bool, list, ``None``, or string.
    """
    value = yaml.safe_load(raw)
    if isinstance(value, str) and _SCIENTIFIC_RE.match(value.strip()):
        return float(value.strip())
    return value


def _set_nested(data: dict[str, Any], path: Sequence[str], value: Any) -> None:
    """Assign ``value`` at a dotted path inside ``data``, validating every key.

    Args:
        data: The plain-dict form of a :class:`RunConfig` (from ``to_dict``).
        path: The dotted key split into components.
        value: The value to assign at the leaf.

    Raises:
        ValueError: If any path component is not a known key, or if a non-leaf component
            is not a config section.
    """
    dotted = ".".join(path)
    current_cls: type = RunConfig
    node = data
    for index, part in enumerate(path):
        known = _field_map(current_cls)
        if part not in known:
            raise ValueError(f"unknown config key: '{dotted}'")
        field_def = known[part]
        if index == len(path) - 1:
            node[part] = value
            return
        nested = _nested_dataclass_type(field_def)
        if nested is None:
            raise ValueError(
                f"config key '{dotted}' descends into '{'.'.join(path[: index + 1])}', "
                "which is not a config section"
            )
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
        current_cls = nested


def config_from_dict(data: Mapping[str, Any]) -> RunConfig:
    """Build a validated :class:`RunConfig` from a mapping.

    Missing keys fall back to the schema defaults, so a partial mapping is valid. Tuple
    fields (``training.optim.betas``, ``data.split``) accept lists and are converted.

    Args:
        data: A mapping of section names to field mappings.

    Returns:
        The constructed and validated configuration.

    Raises:
        ValueError: If the mapping contains an unknown key, a value of the wrong type, or
            a cross-field violation.
    """
    cfg = _build_dataclass(RunConfig, data, prefix="")
    cfg.validate()
    return cfg


def apply_overrides(cfg: RunConfig, overrides: Sequence[str]) -> RunConfig:
    """Return a copy of ``cfg`` with dotted ``key.subkey=value`` overrides applied.

    Values are parsed with :func:`yaml.safe_load`, so ints, floats, bools, lists, and
    ``None`` all work. The result is rebuilt from scratch, which means every per-section
    and cross-field invariant is re-checked against the overridden values.

    Args:
        cfg: The configuration to derive from.
        overrides: Dotted override strings, for example ``"model.vocab_size=16000"``,
            ``"training.optim.lr=1e-3"``, or ``"moe.aux_loss_coefficient=0.02"``.

    Returns:
        A new, validated configuration. ``cfg`` is not modified.

    Raises:
        ValueError: If an override is malformed or names an unknown key.
    """
    data = cfg.to_dict()
    for entry in overrides:
        key, separator, raw_value = entry.partition("=")
        if not separator:
            raise ValueError(f"override {entry!r} MUST have the form 'key.subkey=value'")
        path = [part.strip() for part in key.strip().split(".")]
        if not path or any(part == "" for part in path):
            raise ValueError(f"override {entry!r} MUST name a dotted config key")
        _set_nested(data, path, _parse_override_value(raw_value))
    return config_from_dict(data)


def load_config(
    path: str | Path | None = None,
    overrides: Sequence[str] | None = None,
) -> RunConfig:
    """Load a run configuration from YAML and apply overrides.

    Args:
        path: YAML file to read. ``None`` loads the ``default.yaml`` bundled with the
            package.
        overrides: Optional dotted ``key.subkey=value`` strings applied after loading.

    Returns:
        The fully resolved, validated configuration.

    Raises:
        ValueError: If the file contains an unknown key, a value of the wrong type, or a
            cross-field violation.
    """
    if path is None:
        raw = yaml.safe_load(_read_default_config_text())
    else:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    cfg = config_from_dict(raw)
    if overrides:
        cfg = apply_overrides(cfg, overrides)
    return cfg


def save_config(cfg: RunConfig, path: str | Path) -> None:
    """Write the fully resolved configuration to ``path`` as YAML.

    Every field is written, not just the ones that were overridden, because docs/03
    §11.2 requires the resolved config in a checkpoint and docs/03 §11.4 requires it in
    the run manifest.

    Args:
        cfg: The configuration to serialise.
        path: Destination YAML file; parent directories are created if needed.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(
        cfg.to_dict(),
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
    )
    target.write_text(text, encoding="utf-8")
