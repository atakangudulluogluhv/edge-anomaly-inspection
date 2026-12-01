import numpy as np
import pytest

from anomaly.metrics import (
    aupro,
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


# ---------- AUPRO ----------

def _two_region_masks():
    """One image with a large region (100 px) and a small one (4 px), plus one good image."""
    masks = np.zeros((2, 32, 32), np.uint8)
    masks[0, 2:12, 2:12] = 1      # large
    masks[0, 25:27, 25:27] = 1    # small
    return masks


def test_aupro_perfect_map_is_one():
    masks = _two_region_masks()
    assert aupro(masks.astype(float), masks) == pytest.approx(1.0)


def test_aupro_random_map_is_about_half_max_fpr():
    rng = np.random.default_rng(0)
    masks = np.zeros((20, 64, 64), np.uint8)
    for i in range(20):
        r, c = rng.integers(0, 54, 2)
        masks[i, r:r + 10, c:c + 10] = 1
    maps = rng.random(masks.shape)
    assert aupro(maps, masks, max_fpr=0.3) == pytest.approx(0.15, abs=0.02)


def test_aupro_weights_regions_equally_unlike_pixel_auroc():
    """Finding only the large region: pixel AUROC stays high, AUPRO drops to about 0.6."""
    masks = _two_region_masks()
    maps = np.zeros(masks.shape)
    maps[0, 2:12, 2:12] = 1.0     # small region missed (scores like background)
    assert pixel_auroc(maps, masks) > 0.95
    # Curve: (0, 0) -> (0, 0.5) -> (1, 1); cut at 0.3 gives PRO 0.65, area 0.1725 / 0.3.
    assert aupro(maps, masks) == pytest.approx(0.575)


def test_aupro_ties_are_crossed_together():
    """A constant map carries no information: one jump from (0, 0) to (1, 1) -> 0.15."""
    masks = _two_region_masks()
    assert aupro(np.zeros(masks.shape), masks) == pytest.approx(0.15)


def test_aupro_needs_regions():
    with pytest.raises(ValueError):
        aupro(np.zeros((1, 4, 4)), np.zeros((1, 4, 4)))


# ---------- Wilson CI ----------

def test_wilson_ci_contains_estimate_and_is_bounded():
    lo, hi = wilson_ci(0, 30)
    assert lo == 0.0 and 0.0 < hi < 0.15
    lo, hi = wilson_ci(30, 30)
    assert hi == 1.0 and lo > 0.85
    lo, hi = wilson_ci(15, 30)
    assert lo < 0.5 < hi
