"""Common interface for every method, so evaluation code is written once.

Images go in as uint8 RGB arrays of shape (N, H, W, 3). Each method does its own
normalisation, because the classical method wants raw pixels and the pretrained
CNNs want ImageNet-normalised tensors.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class AnomalyMethod(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, images: np.ndarray) -> "AnomalyMethod":
        """Learn what 'good' looks like from good images only."""

    @abstractmethod
    def score(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Return (image_scores (N,), anomaly_maps (N, H, W) or None).

        Higher means more anomalous. Maps have the same H, W as the input.
        """
