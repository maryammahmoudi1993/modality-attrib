"""Seeding, config loading and self-describing result files."""

import hashlib
import json
from pathlib import Path
from typing import Any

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
