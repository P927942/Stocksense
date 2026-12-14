"""Configuration loading. All tunable numbers live in configs/*.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


class Config(dict):
    """A dict with helpers for resolving repo-relative paths."""

    def path(self, key: str) -> Path:
        p = Path(self["paths"][key])
        return p if p.is_absolute() else ROOT / p


def _read_yaml(path: str | Path) -> dict:
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    return yaml.safe_load(p.read_text())


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path = "configs/base.yaml") -> Config:
    raw = _read_yaml(path)
    if "extends" in raw:  # small override files, e.g. configs/smoke.yaml
        raw = _merge(_read_yaml(raw.pop("extends")), raw)
    cfg = Config(raw)
    cfg["costs"] = _read_yaml(cfg["costs_config"])
    cfg["calendar"] = _read_yaml(cfg["calendar_config"])
    return cfg
