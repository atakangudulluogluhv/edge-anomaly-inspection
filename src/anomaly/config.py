"""Config loading and device selection."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML config. ANOMALY_DATA_ROOT overrides data_root if it is set."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    env_root = os.environ.get("ANOMALY_DATA_ROOT")
    if env_root:
        cfg["data_root"] = env_root
    cfg["data_root"] = str(Path(cfg["data_root"]).expanduser())
    return cfg


def resolve_device(pref: str = "auto") -> str:
    """Return 'cuda', 'mps' or 'cpu'.

    torch is imported here and not at the top of the module, so code that only
    needs the config (and the fast tests) does not pay torch's import time.
    """
    if pref != "auto":
        return pref
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
