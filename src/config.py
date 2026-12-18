"""YAML config loading with dotted-key command-line overrides (e.g. ``env.k=4``)."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

from src.utils import PROJECT_ROOT

DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "default.yaml"


def deep_update(base: dict, new: dict) -> dict:
    """Recursively merge ``new`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_overrides(cfg: dict, overrides: Iterable[str] | None) -> dict:
    """Apply ``["env.k=4", "seed=3"]``-style overrides. Values are parsed as YAML."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got: {item!r}")
        key, raw = item.split("=", 1)
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def load_config(path: str | Path | None = None, overrides: Iterable[str] | None = None) -> dict[str, Any]:
    """Load ``configs/default.yaml`` (or ``path``) and apply overrides.

    If ``path`` is another file, it is merged on top of the defaults, so
    experiment configs only need to list what they change.
    """
    with open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if path is not None and Path(path).resolve() != DEFAULT_CONFIG_PATH.resolve():
        with open(path, "r", encoding="utf-8") as f:
            cfg = deep_update(cfg, yaml.safe_load(f) or {})
    return apply_overrides(cfg, overrides)
