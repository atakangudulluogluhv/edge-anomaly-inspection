"""Metrics. Convention: a higher score means more anomalous, and score > threshold means NOK.

AUROC measures how well the scores rank defects above good parts over all
thresholds. A line runs at ONE threshold, and what counts there is: at an
acceptable false-reject rate (scrapping good parts costs money), what fraction
of defects do we catch? operating_point() reports exactly that.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score


def image_auroc(scores, labels) -> float:
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    if len(np.unique(labels)) < 2:
        raise ValueError("AUROC needs both good (0) and defect (1) samples.")
    return float(roc_auc_score(labels, scores))


def pixel_auroc(maps, masks) -> float:
    """maps, masks: arrays of shape (N, H, W). Masks are binary."""
    maps, masks = np.asarray(maps, np.float32), np.asarray(masks)
    if maps.shape != masks.shape:
        raise ValueError(f"maps {maps.shape} and masks {masks.shape} must have the same shape")
    y = (masks.ravel() > 0).astype(np.uint8)
    if y.min() == y.max():
        raise ValueError("Pixel AUROC needs both normal and anomalous pixels.")
    return float(roc_auc_score(y, maps.ravel()))


def threshold_at_frr(good_scores, frr: float) -> float:
    """Smallest threshold t such that fraction(good_scores > t) <= frr.

    With n good scores we allow at most k = floor(frr * n) of them above t.
    Sorting ascending, t = sorted[n - 1 - k]: every score above that index is
    > t (at most k of them), and any lower t would let one more score through.
    Ties at t count as OK (not > t), so the realised FRR can only be lower than
    the target, never higher. frr = 0 gives t = max(good_scores).

    Note: with n = 50 and frr = 0.01, k = 0, so the 1% threshold equals the max
    calibration score. That is a limit of small calibration sets, not a bug.
    """
    s = np.sort(np.asarray(good_scores, float))
    n = len(s)
    if n == 0:
        raise ValueError("Need at least one good score.")
    if not 0.0 <= frr < 1.0:
        raise ValueError("frr must be in [0, 1).")
    k = int(math.floor(frr * n + 1e-9))  # the epsilon guards against 0.05*100 = 4.999...
    return float(s[n - 1 - k])


def operating_point(scores, labels, threshold: float) -> dict:
    """Confusion matrix and line metrics at a fixed threshold.

    recall = defects caught / all defects   (1 - recall = escape rate)
    frr    = good parts rejected / all good parts
    """
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    pred = scores > threshold
    tp = int(np.sum(pred & (labels == 1)))
    fn = int(np.sum(~pred & (labels == 1)))
    fp = int(np.sum(pred & (labels == 0)))
    tn = int(np.sum(~pred & (labels == 0)))
    n_def, n_good = tp + fn, fp + tn
    return {
        "threshold": float(threshold),
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "recall": tp / n_def if n_def else float("nan"),
        "frr": fp / n_good if n_good else float("nan"),
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
    }


def per_defect_recall(scores, defect_types, threshold: float, good_name: str = "good") -> dict:
    """Recall per defect type: {type: (caught, total, recall)}. Good images are skipped."""
    caught, total = defaultdict(int), defaultdict(int)
    for s, t in zip(np.asarray(scores, float), defect_types):
        if t == good_name:
            continue
        total[t] += 1
        caught[t] += int(s > threshold)
    return {t: (caught[t], total[t], caught[t] / total[t]) for t in sorted(total)}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n (95% by default).

    Used because our counts are small (e.g. 3 rejects out of 30): the normal
    approximation gives intervals below 0 or above 1 there, Wilson does not.
    """
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
