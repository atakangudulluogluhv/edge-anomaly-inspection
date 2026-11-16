"""Classical baseline on synthetic parts: no dataset needed, runs in about a second."""
import cv2
import numpy as np
import pytest

from anomaly.methods.classical import (
    ClassicalGolden, _gray, _polar, _rigid_matrix, estimate_rigid, foreground_centroid, warp,
)

S = 96


def make_part(seed=0) -> np.ndarray:
    """A bright, asymmetric part (disc + one tab, smooth texture) on a dark background."""
    rng = np.random.default_rng(seed)
    tex = cv2.GaussianBlur(rng.random((S, S)).astype(np.float32), (0, 0), 3)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    mask = np.zeros((S, S), np.uint8)
    cv2.circle(mask, (S // 2, S // 2), 28, 1, -1)
    cv2.rectangle(mask, (S // 2 + 20, S // 2 - 6), (S // 2 + 40, S // 2 + 6), 1, -1)  # the tab
    g = np.where(mask > 0, 0.55 + 0.35 * tex, 0.08)
    return (np.repeat(g[..., None], 3, axis=2) * 255).astype(np.uint8)


def rotated(img, angle, shift=(0, 0), noise=0.0, seed=0):
    M = cv2.getRotationMatrix2D((S / 2, S / 2), angle, 1.0)
    M[:, 2] += shift
    out = cv2.warpAffine(img, M, (S, S), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    out += np.random.default_rng(seed).normal(0, noise, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def add_scratch(img):
    out = img.copy()
    cv2.line(out, (S // 2 - 15, S // 2 - 12), (S // 2 + 5, S // 2 - 2), (10, 10, 10), 2)
    return out


@pytest.mark.parametrize("angle", [0, 35, 120, -160])
def test_alignment_recovers_rotation_and_shift(angle):
    part = make_part()
    ref_gray = _gray(part)
    ref_polar = _polar(ref_gray, (S / 2, S / 2))
    moved = rotated(part, angle, shift=(4, -3))
    back = warp(moved, estimate_rigid(moved, ref_gray, ref_polar))
    inside = cv2.erode((ref_gray > 0.3).astype(np.uint8), np.ones((5, 5)))  # ignore edge pixels
    err = np.abs(back.astype(float) - part.astype(float))[inside > 0].mean()
    assert err < 6, f"alignment error {err:.1f} grey levels at {angle} deg"


def test_centroid_finds_object_on_light_background():
    img = np.full((S, S), 0.9, np.float32)
    img[20:40, 50:70] = 0.1  # dark object, light background (like the screw)
    cx, cy = foreground_centroid(img)
    assert abs(cx - 59.5) < 1 and abs(cy - 29.5) < 1


@pytest.mark.parametrize("align", ["rigid", "none"])
def test_flags_synthetic_scratch(align):
    part = make_part()
    rng = np.random.default_rng(1)
    angles = rng.uniform(-180, 180, 25) if align == "rigid" else np.zeros(25)
    good = np.stack([rotated(part, a, noise=2, seed=i) for i, a in enumerate(angles)])
    model = ClassicalGolden(align=align, blur_sigma=1.0).fit(good[:18])

    test_good = good[18:]
    bad_angle = 70 if align == "rigid" else 0
    bad = rotated(add_scratch(part), bad_angle, noise=2, seed=99)[None]
    good_scores, _ = model.score(test_good)
    bad_score, bad_map = model.score(bad)

    assert bad_score[0] > good_scores.max() * 1.5
    # The hottest pixel must be on the scratch (in the ORIGINAL, rotated frame).
    scratch_mask = np.zeros((S, S), np.uint8)
    cv2.line(scratch_mask, (S // 2 - 15, S // 2 - 12), (S // 2 + 5, S // 2 - 2), 1, 2)
    M = cv2.getRotationMatrix2D((S / 2, S / 2), bad_angle, 1.0)  # same rotation as the bad image
    scratch_mask = cv2.warpAffine(scratch_mask, M, (S, S), flags=cv2.INTER_NEAREST)
    scratch_mask = cv2.dilate(scratch_mask, np.ones((7, 7), np.uint8))  # allow for blur
    y, x = np.unravel_index(np.argmax(bad_map[0]), bad_map[0].shape)
    assert scratch_mask[y, x] == 1


def test_polar_is_deterministic_with_off_centre_object():
    """Regression test: without WARP_FILL_OUTLIERS, warpPolar left samples outside
    the image uninitialised, so the rotation estimate changed from call to call."""
    g = _gray(make_part())
    centre = (20.0, 75.0)  # far off-centre: much of the sampling circle is outside
    first = _polar(g, centre)
    for _ in range(20):
        p = _polar(g, centre)
        assert np.isfinite(p).all() and np.array_equal(p, first)


def test_rigid_matrix_moves_centre():
    M = _rigid_matrix((30.0, 40.0), 0.0, (S, S))
    assert np.allclose(M @ [30, 40, 1], [S / 2, S / 2])
