"""Seeding, config loading and self-describing result files."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config whose top level is a mapping with an integer ``seed``."""
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    if type(config.get("seed")) is not int:
        raise ValueError(f"{path}: an integer 'seed' is required")
    return config


def config_hash(config: dict[str, Any]) -> str:
    """Return a short hash that does not depend on key order."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def spawn_rngs(seed: int, names: list[str]) -> dict[str, np.random.Generator]:
    """Create one independent generator per named random component.

    Streams are assigned by position, so append new names at the end to keep
    earlier streams unchanged.
    """
    if len(set(names)) != len(names):
        raise ValueError("stream names must be unique")
    children = np.random.SeedSequence(seed).spawn(len(names))
    return {name: np.random.default_rng(child) for name, child in zip(names, children)}


def save_result(
    out_dir: str | Path, config: dict[str, Any], metrics: dict[str, Any]
) -> Path:
    """Write metrics together with the config that produced them.

    Existing files are never overwritten.
    """
    digest = config_hash(config)
    out_path = Path(out_dir) / f"{digest}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"config_hash": digest, "config": config, "metrics": metrics}
    text = json.dumps(record, indent=2, sort_keys=True, allow_nan=False)
    with open(out_path, "x", encoding="utf-8") as handle:
        handle.write(text + "\n")
    return out_path
