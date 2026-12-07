"""Configuration: package defaults (every ``defaults_*.yaml``) deep-merged with one user YAML."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

_PKG_DIR = Path(__file__).resolve().parent
CONFIG_DIR_KEY = "_config_dir"


def deep_merge(base: dict, override: dict) -> dict:
    """New dict: ``base`` with ``override`` applied; nested dicts merge, everything else is replaced."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_defaults() -> dict:
    """All package default files merged in name order."""
    cfg: dict = {}
    for path in sorted(_PKG_DIR.glob("defaults_*.yaml")):
        cfg = deep_merge(cfg, yaml.safe_load(path.read_text()) or {})
    return cfg


def load_config(path: str | Path) -> dict:
    """Defaults merged with the user YAML at ``path``; remembers the YAML's folder for relative paths."""
    path = Path(path).resolve()
    cfg = deep_merge(load_defaults(), yaml.safe_load(path.read_text()) or {})
    cfg[CONFIG_DIR_KEY] = str(path.parent)
    return cfg


def resolve_path(cfg: dict, value: str | Path) -> Path:
    """``value`` as an absolute path; relative paths are taken from the config file's folder."""
    p = Path(value).expanduser()
    return p if p.is_absolute() else (Path(cfg.get(CONFIG_DIR_KEY, ".")) / p).resolve()


def job_dir(cfg: dict) -> Path:
    """``<work_dir>/<aoi name>``: the root of every output of this job."""
    return resolve_path(cfg, cfg["paths"]["work_dir"]) / str(cfg["aoi"]["name"])


def require(cfg: dict, *keys: str) -> Any:
    """Value at a dotted path; a clear error when it is missing or null."""
    node: Any = cfg
    for key in keys:
        if not isinstance(node, dict) or node.get(key) is None:
            raise KeyError(f"config value missing: {'.'.join(keys)}")
        node = node[key]
    return node
