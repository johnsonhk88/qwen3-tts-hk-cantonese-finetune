"""YAML config loading with env expansion and CLI overrides."""

from __future__ import annotations

import argparse
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import yaml

ENV_PATTERN = re.compile(r"\$\{([^}:]+)(?::-([^}]*))?\}")


def project_root() -> Path:
    start = Path(__file__).resolve()
    for parent in [start.parent, *start.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def deep_merge(base: dict[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def expand_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if not isinstance(value, str):
        return value

    def _replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        return os.environ.get(name, default if default is not None else "")

    return ENV_PATTERN.sub(_replace, value)


def cfg_get(cfg: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = cfg
    for key in keys:
        if not isinstance(cur, Mapping) or key not in cur:
            return default
        cur = cur[key]
    return cur


def set_path(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur: dict[str, Any] = cfg
    for key in keys[:-1]:
        nxt = cur.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[key] = nxt
        cur = nxt
    cur[keys[-1]] = value


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def resolve_config_path(path: str | Path, root: Path | None = None) -> Path:
    root = root or project_root()
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    cwd_path = Path.cwd() / candidate
    if cwd_path.exists():
        return cwd_path.resolve()
    return (root / candidate).resolve()


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    root = project_root()
    default_path = root / "configs" / "default.yaml"
    cfg: dict[str, Any] = load_yaml(default_path) if default_path.exists() else {}

    if config_path:
        overlay_path = resolve_config_path(config_path, root)
        if not overlay_path.exists():
            raise FileNotFoundError(f"Config not found: {overlay_path}")
        if overlay_path.resolve() != default_path.resolve():
            cfg = deep_merge(cfg, load_yaml(overlay_path))

    cfg = expand_env(cfg)
    cfg["_project_root"] = str(root)
    return cfg


def resolve_path(path: str | Path | None, root: Path | None = None) -> Path | None:
    if path is None or path == "":
        return None
    root = root or project_root()
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    cwd_path = Path.cwd() / candidate
    if cwd_path.exists():
        return cwd_path.resolve()
    return (root / candidate).resolve()


def resolve_media_path(path: str, data_root: Path) -> str:
    candidate = Path(path)
    if candidate.is_absolute():
        return str(candidate)
    cwd_path = Path.cwd() / candidate
    if cwd_path.exists():
        return str(cwd_path.resolve())
    stripped = path[2:] if path.startswith("./") else path
    return str((data_root / stripped).resolve())


def add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="YAML experiment config (merged over configs/default.yaml)",
    )


def apply_cli_overrides(cfg: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    out = deepcopy(cfg)
    for dotted, value in overrides.items():
        if value is None:
            continue
        set_path(out, dotted, value)
    return out
