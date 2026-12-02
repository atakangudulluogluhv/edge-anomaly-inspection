"""Anomaly detection methods. All share the interface in base.py."""
from __future__ import annotations

from .base import AnomalyMethod


def build_method(name: str, category: str, cfg: dict, **params) -> AnomalyMethod:
    """Create a method from the config. `params` are the hyperparameters being tried."""
    if name == "classical":
        from .classical import ClassicalGolden

        c = cfg["classical"]
        return ClassicalGolden(align=c["align"][category], std_floor=c["std_floor"], **params)
    if name == "autoencoder":
        from .autoencoder import ConvAutoencoder

        c = cfg["autoencoder"]
        return ConvAutoencoder(augment=c["augment"][category], epochs=c["epochs"], lr=c["lr"],
                               batch_size=cfg["batch_size"], map_blur_sigma=c["map_blur_sigma"],
                               device=cfg["device"], score_device=c["score_device"],
                               seed=cfg["seed"], verbose=True, **params)
    if name == "patchcore":
        from .patchcore import PatchCore

        c = cfg["patchcore"]
        return PatchCore(map_blur_sigma=c["map_blur_sigma"], max_candidates=c["max_candidates"],
                         batch_size=cfg["batch_size"], device=cfg["device"],
                         score_device=c["score_device"], seed=cfg["seed"], **params)
    raise ValueError(f"unknown method {name!r}")
