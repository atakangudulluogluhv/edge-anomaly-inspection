"""Anomaly detection methods. All share the interface in base.py."""
from __future__ import annotations

from .base import AnomalyMethod


def build_method(name: str, category: str, cfg: dict, **params) -> AnomalyMethod:
    """Create a method from the config. `params` are the hyperparameters being tried."""
    if name == "classical":
        from .classical import ClassicalGolden

        c = cfg["classical"]
        return ClassicalGolden(align=c["align"][category], std_floor=c["std_floor"], **params)
    raise ValueError(f"unknown method {name!r}")
