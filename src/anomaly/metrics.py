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


def aupro(maps, masks, max_fpr: float = 0.3) -> float:
    """Normalised area under the per-region overlap (PRO) curve up to max_fpr.

    Pixel AUROC counts pixels, so large defects and the easy background
    dominate it. AUPRO instead treats every connected defect region (8-connected,
    per image) as one unit:
        PRO(t) = mean over regions of (fraction of the region with map > t)
        FPR(t) = fraction of all defect-free pixels with map > t
    The PRO-vs-FPR curve is integrated from FPR 0 to max_fpr (higher FPRs are
    useless on a line) and divided by max_fpr, so a perfect map gives 1. A
    random map has PRO = FPR on average, so it gives max_fpr / 2 (0.15 for 0.3).

    Exact computation instead of a threshold grid: sort all pixels by score;
    lowering the threshold past a pixel adds 1/(region size * n_regions) to PRO
    if it is a defect pixel and 1/n_ok to FPR otherwise, so both curves are
    cumulative sums. Tied scores are crossed together (only the last point of
    each tie group is kept).
    """
    from scipy import ndimage

    maps = np.asarray(maps, np.float64)
    masks = np.asarray(masks) > 0
    if maps.shape != masks.shape:
        raise ValueError(f"maps {maps.shape} and masks {masks.shape} must have the same shape")
    if not 0.0 < max_fpr <= 1.0:
        raise ValueError("max_fpr must be in (0, 1].")

    pro_w = np.zeros(maps.shape, np.float64)
    n_regions = 0
    eight = np.ones((3, 3), int)
    for i in range(len(masks)):
        lab, n = ndimage.label(masks[i], structure=eight)
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel())
        w = np.zeros(n + 1)
        w[1:] = 1.0 / sizes[1:]
        pro_w[i] = w[lab]
        n_regions += n
    n_ok = int((~masks).sum())
    if n_regions == 0 or n_ok == 0:
        raise ValueError("AUPRO needs at least one defect region and some defect-free pixels.")
    pro_w /= n_regions
    fpr_w = (~masks).astype(np.float64) / n_ok

    order = np.argsort(-maps.ravel(), kind="stable")
    s = maps.ravel()[order]
    fpr = np.cumsum(fpr_w.ravel()[order])
    pro = np.cumsum(pro_w.ravel()[order])
    last_of_tie = np.append(s[1:] != s[:-1], True)
    fpr = np.concatenate([[0.0], fpr[last_of_tie]])
    pro = np.concatenate([[0.0], pro[last_of_tie]])

    # Cut the curve at max_fpr, interpolating the last point.
    k = int(np.searchsorted(fpr, max_fpr, side="right"))
    if k < len(fpr):
        f0, f1, p0, p1 = fpr[k - 1], fpr[k], pro[k - 1], pro[k]
        p_cut = p0 + (p1 - p0) * (max_fpr - f0) / (f1 - f0) if f1 > f0 else p1
        fpr = np.append(fpr[:k], max_fpr)
        pro = np.append(pro[:k], p_cut)
    return float(np.trapezoid(pro, fpr) / max_fpr)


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
