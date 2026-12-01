"""Known faults injected into healthy units, so detection and attribution can be scored exactly.

The real SECOM fails carry little signal in the measurements. Injecting faults
into healthy test units gives ground truth for two questions:
    1. Which methods catch which kind of fault?
    2. Does the method point at the measurement that was actually changed?

All faults are applied in standardised (robust z) units, before clipping. Since
the preprocessing is per-measurement and affine, this equals changing the raw
value by the same number of that measurement's robust sigmas.

Fault types (one per unit, each unit gets its own randomly chosen measurement):
    spike        one measurement jumps by `spike_sigma` (default 8): a sensor or
                 process step that clearly leaves the normal range.
    shift        one measurement moves by `shift_sigma` (default 3): a smaller
                 deviation, around the edge of the normal range.
    corr_break   for a pair (j, k) that is strongly correlated in healthy units
                 (|r| >= min_corr), set z_j := -sign(r) * z_k on a unit where
                 1.5 <= |z_k| <= 3. Both values stay in their normal ranges,
                 but the relationship between them is reversed: "each value
                 fine on its own, together wrong".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Injected:
    Z: np.ndarray          # (N, F) faulty copies of the input units
    feature: np.ndarray    # (N,) changed measurement (column index), -1 = not injected
    partner: np.ndarray    # (N,) corr_break: the correlated partner k, else -1


def eligible_features(Z_fit: np.ndarray, min_unique: int = 20, max_tail: float = 0.01) -> np.ndarray:
    """Measurements with a continuous, well-behaved healthy distribution.

    Excludes nearly discrete measurements (a +3 sigma shift means little there)
    and heavy-tailed ones (spikes are normal for them), so a missed fault is the
    method's fault, not the measurement's.
    """
    uniq = np.array([len(np.unique(Z_fit[:, j])) for j in range(Z_fit.shape[1])])
    tail = (np.abs(Z_fit) > 5).mean(0)
    return np.where((uniq >= min_unique) & (tail <= max_tail))[0]


def correlated_pairs(Z_fit: np.ndarray, features: np.ndarray, min_corr: float = 0.9) -> np.ndarray:
    """(P, 2) array of (j, k) with |corr| >= min_corr on fit, both directions, j != k."""
    C = np.corrcoef(Z_fit[:, features], rowvar=False)
    np.fill_diagonal(C, 0)
    a, b = np.where(np.abs(np.nan_to_num(C)) >= min_corr)
    return np.stack([features[a], features[b]], 1)


def inject(Z: np.ndarray, kind: str, features: np.ndarray, rng: np.random.Generator,
           Z_fit: np.ndarray | None = None, spike_sigma: float = 8.0, shift_sigma: float = 3.0,
           min_corr: float = 0.9) -> Injected:
    """Return a faulty copy of every row of Z (unclipped standardised values)."""
    n = len(Z)
    out = Z.copy()
    feat = np.full(n, -1)
    partner = np.full(n, -1)

    if kind in ("spike", "shift"):
        size = spike_sigma if kind == "spike" else shift_sigma
        feat = rng.choice(features, n)
        sign = rng.choice([-1.0, 1.0], n)
        out[np.arange(n), feat] += sign * size
    elif kind == "corr_break":
        if Z_fit is None:
            raise ValueError("corr_break needs Z_fit to find correlated pairs")
        pairs = correlated_pairs(Z_fit, features, min_corr)
        if len(pairs) == 0:
            raise ValueError("no correlated pairs found")
        r = np.array([np.corrcoef(Z_fit[:, j], Z_fit[:, k])[0, 1] for j, k in pairs])
        for i in range(n):
            zk = np.abs(Z[i, pairs[:, 1]])
            ok = np.where((zk >= 1.5) & (zk <= 3.0))[0]
            if len(ok) == 0:
                continue        # no usable pair on this unit: left un-injected
            p = rng.choice(ok)
            j, k = pairs[p]
            out[i, j] = -np.sign(r[p]) * Z[i, k]
            feat[i], partner[i] = j, k
    else:
        raise ValueError(f"unknown fault kind {kind!r}")
    return Injected(out, feat, partner)


def attribution_hits(contrib: np.ndarray, feature: np.ndarray, partner: np.ndarray,
                     top: int = 1) -> np.ndarray:
    """(N,) bool: is the changed measurement (or its pair partner) among the top-`top` contributions?"""
    order = np.argsort(-contrib, axis=1)[:, :top]
    hit = (order == feature[:, None]).any(1)
    hit |= (partner[:, None] >= 0).ravel() & (order == partner[:, None]).any(1)
    return hit


def station_subset(Z_fit: np.ndarray, features: np.ndarray, k: int, rng: np.random.Generator,
                   min_corr: float = 0.9) -> np.ndarray:
    """k measurements made of correlated pairs, like one test station measuring related quantities.

    SECOM has 434 usable measurements; an end-of-line test station has tens.
    In high dimension a single-measurement fault is diluted (summed scores) or
    drowned by multiple testing (max scores), so the method comparison is run
    on station-sized subsets too. Pairs are drawn at random until k
    measurements are collected, so every subset contains correlated pairs for
    the corr_break fault.
    """
    pairs = correlated_pairs(Z_fit, features, min_corr)
    chosen: list[int] = []
    for p in rng.permutation(len(pairs)):
        for j in pairs[p]:
            if j not in chosen:
                chosen.append(int(j))
        if len(chosen) >= k:
            break
    return np.array(sorted(chosen[:k]))
