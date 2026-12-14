"""Read audio YAML once per worker and resolve project-relative runtime paths."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(os.getenv("GO1_CONFIG", PROJECT_ROOT / "config/system.yaml"))
if not CONFIG_PATH.is_absolute():
    CONFIG_PATH = PROJECT_ROOT / CONFIG_PATH

with CONFIG_PATH.open("r", encoding="utf-8") as f:
    _DATA = yaml.safe_load(f) or {}


def get(dotted: str, default: Any = None) -> Any:
    cur: Any = _DATA
    for key in dotted.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def project_path(dotted: str) -> Path:
    value = Path(str(get(dotted)))
    return value if value.is_absolute() else PROJECT_ROOT / value


def ensure_runtime_dirs() -> None:
    project_path("project.runtime_dir").mkdir(parents=True, exist_ok=True)
    project_path("project.log_dir").mkdir(parents=True, exist_ok=True)
