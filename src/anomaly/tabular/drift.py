"""Slow drift: monitors that judge one unit at a time against monitors with memory.

A stream is (T, F) or (S, T, F) standardised units in production order. Every
monitor maps it to one statistic per unit, using only that unit and earlier ones:
    limits_unit       largest |z_j| / L_j of the unit            (no memory)
    mahalanobis_unit  Mahalanobis distance of the unit           (no memory)
    ewma              largest standardised EWMA over measurements
    mewma             Mahalanobis distance of the EWMA vector

EWMA: E_t = (1 - lam) E_{t-1} + lam z_t, E_0 = 0. Noise averages out (variance
lam / (2 - lam) of one unit's) while a drift stays, so small shifts show up.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter


def ramp(T: int, onset: int, length: int, size: float) -> np.ndarray:
    """(T,) drift offset: 0 before `onset`, linear to `size` over `length` units, then constant."""
    return np.clip((np.arange(T) - onset + 1) / length, 0, 1) * size


def ewma(Z: np.ndarray, lam: float) -> np.ndarray:
    """EWMA along the unit axis (second to last), started at 0."""
    return lfilter([lam], [1, -(1 - lam)], Z, axis=-2)


class Monitors:
    """Unit models come from fit; the EWMA centre and spread come from the reference units."""

    def __init__(self, limits, maha, Z_ref: np.ndarray, lam: float, clip: float):
        self.limits, self.maha, self.lam, self.clip = limits, maha, lam, clip
        R = np.clip(Z_ref, -clip, clip)
        self.mean, self.std = R.mean(0), np.maximum(R.std(0), 1e-6)

    def statistics(self, Z: np.ndarray) -> dict[str, np.ndarray]:
        F = Z.shape[-1]
        C = np.clip(Z, -self.clip, self.clip)
        E = ewma(C - self.mean, self.lam)
        var = self.lam / (2 - self.lam)
        return {
            "limits_unit": self.limits.score(Z.reshape(-1, F)).reshape(Z.shape[:-1]),
            "mahalanobis_unit": self.maha.score(C.reshape(-1, F)).reshape(Z.shape[:-1]),
            "ewma": (np.abs(E) / (self.std * np.sqrt(var))).max(-1),
            "mewma": ((E @ self.maha.P) * E).sum(-1) / var,
        }


def first_alarm(stat: np.ndarray, threshold: float) -> np.ndarray:
    """(S,) index of the first unit above the threshold, T if there is none."""
    hit = stat > threshold
    return np.where(hit.any(-1), hit.argmax(-1), stat.shape[-1])
