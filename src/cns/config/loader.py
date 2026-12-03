"""YAML configuration loader with inheritance (`inherits:`), deep merge, and CLI override tracking."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Type, TypeVar

import yaml

from cns.config.schema import ProjectConfig

T = TypeVar("T")


def _deep_merge(base: Dict[str, Any], patch: Mapping[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in patch.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge(dict(out[k]), v)
        else:
            out[k] = v
    return out


def _load_yaml_raw(path: Path, seen: Optional[set[Path]] = None) -> Dict[str, Any]:
    resolved = path.resolve()
    branch_seen = set(seen) if seen else set()
    if resolved in branch_seen:
        raise ValueError(f"Circular config inheritance detected: {resolved}")
    branch_seen.add(resolved)

    try:
        data = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML syntax in {resolved}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {resolved}")

    parent_rel = data.pop("inherits", None)
    if parent_rel is not None:
        if not isinstance(parent_rel, str) or not parent_rel.strip():
            raise ValueError(f"'inherits' must be a non-empty relative path string in {resolved}, got: {parent_rel!r}")
        parent_path = (resolved.parent / parent_rel).resolve()
        parent_data = _load_yaml_raw(parent_path, seen=branch_seen)
        data = _deep_merge(parent_data, data)
    return data


def _coerce_dataclass(cls: Type[T], data: Mapping[str, Any]) -> T:
    kwargs: Dict[str, Any] = {}
    valid = {f.name: f for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(data) - set(valid)
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    default_inst = cls()
    for name in valid:
        if name not in data:
            continue
        val = data[name]
        cur_val = getattr(default_inst, name)
        if is_dataclass(cur_val):
            if not isinstance(val, Mapping):
                raise ValueError(
                    f"Config section '{name}' for {cls.__name__} must be a mapping, got {type(val).__name__}"
                )
            kwargs[name] = _coerce_dataclass(type(cur_val), val)
        else:
            kwargs[name] = val
    return cls(**kwargs)  # type: ignore[return-value]


def parse_override_items(items: Iterable[str]) -> Dict[str, Any]:
    """Parse ['model.noto_weight=400', 'inference.bmp_binary=true'] into a nested dict."""
    patch: Dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item!r}")
        key_path, raw_val = item.split("=", 1)
        try:
            val = yaml.safe_load(raw_val)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML value in override {item!r}: {exc}") from exc
        if isinstance(val, (datetime.date, datetime.datetime)):
            val = raw_val.strip()
        parts = [p.strip() for p in key_path.split(".") if p.strip()]
        if not parts:
            raise ValueError(f"Empty override key in: {item!r}")
        cur = patch
        for p in parts[:-1]:
            nxt = cur.get(p)
            if not isinstance(nxt, dict):
                nxt = {}
                cur[p] = nxt
            cur = nxt
        cur[parts[-1]] = val
    return patch


def load_config(
    config_path: Optional[Path] = None,
    *,
    overrides: Optional[Mapping[str, Any] | Iterable[str]] = None,
    override_strs: Iterable[str] = (),
) -> ProjectConfig:
    """Load ProjectConfig from optional YAML file + dict or `k.v=val` CLI overrides."""
    merged: Dict[str, Any] = {}
    if config_path is not None:
        merged = _load_yaml_raw(Path(config_path))
    if overrides:
        if isinstance(overrides, Mapping):
            merged = _deep_merge(merged, overrides)
        else:
            merged = _deep_merge(merged, parse_override_items(overrides))
    if override_strs:
        merged = _deep_merge(merged, parse_override_items(override_strs))
    return _coerce_dataclass(ProjectConfig, merged)
