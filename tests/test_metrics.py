import numpy as np
import pytest

from anomaly.metrics import (
    image_auroc,
    operating_point,
    per_defect_recall,
    pixel_auroc,
    threshold_at_frr,
    wilson_ci,
)


# ---------- threshold_at_frr ----------

def test_threshold_frr_zero_is_max():
    good = np.array([0.1, 0.5, 0.3, 0.9])
    assert threshold_at_frr(good, 0.0) == 0.9


def test_threshold_allows_floor_frr_times_n_above():
    good = np.arange(100, dtype=float)       # 0..99
    t = threshold_at_frr(good, 0.05)          # k = 5 -> t = sorted[94]
    assert t == 94.0
    assert np.sum(good > t) == 5


def test_threshold_non_integer_count_rounds_down():
    good = np.arange(30, dtype=float)        # 1% of 30 = 0.3 -> k = 0
    assert threshold_at_frr(good, 0.01) == 29.0
    good = np.arange(50, dtype=float)        # 5% of 50 = 2.5 -> k = 2
    t = threshold_at_frr(good, 0.05)
    assert t == 47.0 and np.sum(good > t) == 2


def test_threshold_with_ties_never_exceeds_target():
    good = np.array([1, 1, 1, 1, 2, 2, 2, 2, 2, 2], dtype=float)
    for frr in [0.0, 0.1, 0.2, 0.5, 0.9]:
        t = threshold_at_frr(good, frr)
        assert np.mean(good > t) <= frr + 1e-12


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("frr", [0.01, 0.05, 0.1, 0.25])
def test_threshold_realised_frr_le_target_and_minimal(seed, frr):
    good = np.random.default_rng(seed).normal(size=73)
    t = threshold_at_frr(good, frr)
    assert np.mean(good > t) <= frr
    # Minimal: any smaller candidate threshold would break the target.
    lower = good[good < t]
    if lower.size:
        assert np.mean(good > lower.max()) > frr


def test_threshold_rejects_bad_input():
    with pytest.raises(ValueError):
        threshold_at_frr([], 0.01)
    with pytest.raises(ValueError):
        threshold_at_frr([1.0], 1.0)


# ---------- operating point ----------

def test_operating_point_confusion():
    scores = np.array([0.1, 0.2, 0.8, 0.9, 0.4, 0.7])
    labels = np.array([0, 0, 0, 1, 1, 1])
    op = operating_point(scores, labels, threshold=0.5)
    assert (op["tp"], op["fn"], op["fp"], op["tn"]) == (2, 1, 1, 2)
    assert op["recall"] == pytest.approx(2 / 3)
    assert op["frr"] == pytest.approx(1 / 3)
    assert op["precision"] == pytest.approx(2 / 3)


def test_operating_point_score_equal_to_threshold_is_ok():
    op = operating_point([0.5, 0.5], [0, 1], threshold=0.5)
    assert op["fp"] == 0 and op["fn"] == 1


def test_calib_threshold_applied_to_test_end_to_end():
    rng = np.random.default_rng(0)
    calib_good = rng.normal(0, 1, 1000)
    t = threshold_at_frr(calib_good, 0.05)
    test_scores = np.concatenate([rng.normal(0, 1, 2000), rng.normal(4, 1, 500)])
    test_labels = np.array([0] * 2000 + [1] * 500)
    op = operating_point(test_scores, test_labels, t)
    assert 0.03 < op["frr"] < 0.07       # same distribution -> FRR close to 5%
    assert op["recall"] > 0.95


# ---------- per-defect recall ----------

def test_per_defect_recall():
    scores = [0.9, 0.1, 0.8, 0.7, 0.2, 0.95]
    types = ["scratch", "scratch", "bent", "bent", "good", "good"]
    r = per_defect_recall(scores, types, threshold=0.5)
    assert r == {"bent": (2, 2, 1.0), "scratch": (1, 2, 0.5)}


# ---------- AUROC ----------

def test_image_auroc_perfect_and_inverted():
    labels = [0, 0, 1, 1]
    assert image_auroc([0.1, 0.2, 0.8, 0.9], labels) == 1.0
    assert image_auroc([0.9, 0.8, 0.2, 0.1], labels) == 0.0


def test_image_auroc_needs_both_classes():
    with pytest.raises(ValueError):
        image_auroc([0.1, 0.2], [0, 0])


def test_pixel_auroc():
    masks = np.zeros((2, 4, 4), np.uint8)
    masks[1, 1:3, 1:3] = 1
    maps = masks.astype(float) + 0.01 * np.random.default_rng(0).random(masks.shape)
    assert pixel_auroc(maps, masks) == 1.0
    with pytest.raises(ValueError):
        pixel_auroc(maps[:, :2], masks)


# ---------- Wilson CI ----------

def test_wilson_ci_contains_estimate_and_is_bounded():
    lo, hi = wilson_ci(0, 30)
    assert lo == 0.0 and 0.0 < hi < 0.15
    lo, hi = wilson_ci(30, 30)
    assert hi == 1.0 and lo > 0.85
    lo, hi = wilson_ci(15, 30)
    assert lo < 0.5 < hi
