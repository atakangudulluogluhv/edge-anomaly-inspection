"""Classical baseline: align -> compare with a median 'golden' image -> per-pixel statistics.

This is what many factory vision systems still do. Steps:

1. Alignment (optional, per category). Parts like metal nuts and screws lie at a
   random angle, so a pixel-by-pixel comparison is useless without it.
   - Coarse: move the object's centroid to the image centre, then find the
     rotation by circular cross-correlation in polar coordinates (a rotation
     of the image is a shift along the angle axis of its polar image, so one
     FFT tests all 360 degrees at once).
   - Fine: ECC (OpenCV's intensity-based image registration) with a rigid
     (rotation + translation) model, started from the coarse result.
   For transistor we do NOT align the object: one defect type is
   'misplaced', so aligning the transistor would erase the defect.

2. Golden image = pixel-wise MEDIAN of the aligned good images. The median
   ignores the occasional dirty or slightly misaligned image; a mean would not.

3. For each good image: d = colour distance to golden, blurred. Per pixel we
   store mean(d) and std(d). Edges and shiny areas vary a lot even on good
   parts and get a large std, so they do not trigger alarms.

4. Anomaly map for a new image: z = (d - mean) / std. Image score = max(z).
   "Pixel NOK if d > mean + k*std" and "image NOK if max(z) > k" are the same
   rule, so k is exactly the image threshold we set on the calibration set
   at a fixed false-reject rate. No separate k to hand-tune.
"""
from __future__ import annotations

import cv2
import numpy as np

from .base import AnomalyMethod

ANGLE_BINS = 720  # 0.5 degree resolution for the coarse rotation search


# ---------------------------------------------------------------- alignment

def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def foreground_centroid(gray: np.ndarray) -> tuple[float, float]:
    """Centroid (x, y) of the object, segmented with Otsu's threshold.

    The background side is decided from the image border, so this works for
    a dark part on a light background (screw) and the opposite (metal nut).
    """
    g8 = cv2.GaussianBlur((gray * 255).astype(np.uint8), (5, 5), 0)
    t, _ = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([g8[0], g8[-1], g8[:, 0], g8[:, -1]])
    mask = (g8 < t) if border.mean() > t else (g8 > t)
    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    if m["m00"] == 0:  # nothing segmented: fall back to the image centre
        h, w = gray.shape
        return (w / 2.0, h / 2.0)
    return (m["m10"] / m["m00"], m["m01"] / m["m00"])


def _polar(gray: np.ndarray, center) -> np.ndarray:
    """Polar image: rows = angle (ANGLE_BINS over 360 deg), columns = radius."""
    h, w = gray.shape
    r_bins = max(h, w) // 2
    # WARP_FILL_OUTLIERS is essential: when the centroid is off-centre, part of
    # the sampling circle lies outside the image. Without this flag OpenCV leaves
    # those output cells UNINITIALISED (random memory), which made the rotation
    # estimate randomly wrong. Found through a flaky unit test.
    p = cv2.warpPolar(gray, (r_bins, ANGLE_BINS), center, min(h, w) / 2.0,
                      cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR + cv2.WARP_FILL_OUTLIERS)
    return p - p.mean()


def estimate_rotation(ref_polar: np.ndarray, gray: np.ndarray, center) -> float:
    """Angle in degrees (OpenCV convention, counter-clockwise) that rotates
    `gray` about `center` onto the reference."""
    p = _polar(gray, center)
    # Circular cross-correlation along the angle axis, summed over radius.
    corr = np.fft.ifft(np.fft.fft(ref_polar, axis=0) * np.conj(np.fft.fft(p, axis=0)), axis=0)
    shift = int(np.argmax(corr.real.sum(axis=1)))
    return -shift * 360.0 / ANGLE_BINS


def _rigid_matrix(center, angle_deg: float, out_size: tuple[int, int]) -> np.ndarray:
    """Rotate about `center` by angle, then move `center` to the image centre."""
    w, h = out_size
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    M[0, 2] += w / 2.0 - center[0]
    M[1, 2] += h / 2.0 - center[1]
    return M


def _to3(M: np.ndarray) -> np.ndarray:
    return np.vstack([M, [0.0, 0.0, 1.0]])


def estimate_rigid(img: np.ndarray, ref_gray: np.ndarray, ref_polar: np.ndarray,
                   refine: bool = True) -> np.ndarray:
    """2x3 affine matrix A that maps img (uint8 RGB) onto the centred reference."""
    h, w = img.shape[:2]
    gray = _gray(img)
    c = foreground_centroid(gray)
    M = _rigid_matrix(c, estimate_rotation(ref_polar, gray, c), (w, h))
    if not refine:
        return M
    coarse = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    try:
        W = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5)
        _, W = cv2.findTransformECC(ref_gray, coarse, W, cv2.MOTION_EUCLIDEAN, criteria, None, 5)
    except cv2.error:
        return M  # ECC did not converge: keep the coarse alignment
    # ECC's W maps reference coords -> coarse coords, so the full forward
    # transform is W^-1 . M. Composing lets us warp the image only once
    # (one interpolation instead of two) and invert it exactly later.
    return (np.linalg.inv(_to3(W.astype(np.float64))) @ _to3(M))[:2]


def warp(img: np.ndarray, A: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    # BORDER_REPLICATE: pixels rotated in from outside copy the nearby
    # background instead of becoming black (black would look like a defect).
    return cv2.warpAffine(img, A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- method

class ClassicalGolden(AnomalyMethod):
    name = "classical"

    def __init__(self, align: str = "rigid", blur_sigma: float = 2.0, std_floor: float = 0.02,
                 refine: bool = True):
        if align not in ("rigid", "none"):
            raise ValueError("align must be 'rigid' or 'none'")
        self.align = align
        self.blur_sigma = blur_sigma
        # Minimum std. Flat background pixels have std close to 0, and dividing
        # by ~0 would make a tiny bit of sensor noise look like a huge anomaly.
        self.std_floor = std_floor
        self.refine = refine

    # -- helpers
    def _transforms(self, images: np.ndarray) -> list[np.ndarray]:
        return [estimate_rigid(im, self.ref_gray_, self.ref_polar_, self.refine) for im in images]

    def _align_all(self, images: np.ndarray) -> np.ndarray:
        return np.stack([warp(im, A) for im, A in zip(images, self._transforms(images))])

    def _distance(self, images: np.ndarray) -> np.ndarray:
        """Blurred colour distance to the golden image, shape (N, H, W).

        Colour (not grey) because some defects are colour changes, e.g. the
        'color' defect on metal_nut. The blur removes single-pixel noise and
        tiny alignment errors; sigma is chosen on the validation split.
        """
        x = images.astype(np.float32) / 255.0
        d = np.sqrt(((x - self.golden_) ** 2).sum(axis=-1))
        if self.blur_sigma > 0:
            d = np.stack([cv2.GaussianBlur(di, (0, 0), self.blur_sigma) for di in d])
        return d

    def _set_reference(self, golden_u8: np.ndarray) -> None:
        g = _gray(golden_u8)
        self.ref_gray_ = g
        self.ref_polar_ = _polar(g, (g.shape[1] / 2.0, g.shape[0] / 2.0))

    # -- interface
    def fit(self, images: np.ndarray) -> "ClassicalGolden":
        if self.align == "rigid":
            # The reference must be centred, so centre the first image on its
            # centroid first (rotation 0), then align everything to it.
            first = images[0]
            c = foreground_centroid(_gray(first))
            h, w = first.shape[:2]
            self._set_reference(warp(first, _rigid_matrix(c, 0.0, (w, h))))
            aligned = self._align_all(images)
            # Second pass: re-align to the median, which is a cleaner reference
            # than any single image.
            self._set_reference(np.median(aligned, axis=0).astype(np.uint8))
            aligned = self._align_all(images)
        else:
            aligned = images
        self.golden_ = np.median(aligned.astype(np.float32) / 255.0, axis=0)
        if self.align == "rigid":
            self._set_reference((self.golden_ * 255).astype(np.uint8))

        d = self._distance(aligned)
        self.mean_ = d.mean(axis=0)
        self.std_ = np.maximum(d.std(axis=0), self.std_floor)
        # Note: these statistics are computed on the same images the golden
        # image came from, so std is slightly optimistic. That is fine: the
        # decision threshold is set later on the separate calibration images.
        return self

    def score(self, images: np.ndarray):
        if self.align == "none":
            z = (self._distance(images) - self.mean_) / self.std_
            return z.reshape(len(z), -1).max(axis=1), z
        As = self._transforms(images)
        aligned = np.stack([warp(im, A) for im, A in zip(images, As)])
        z = (self._distance(aligned) - self.mean_) / self.std_
        # Image score from the aligned frame (that is where the comparison is
        # made). The map is then warped back to the ORIGINAL frame so it lines
        # up with the original image and its ground-truth mask.
        scores = z.reshape(len(z), -1).max(axis=1)
        h, w = images.shape[1:3]
        maps = np.stack([
            cv2.warpAffine(zi, cv2.invertAffineTransform(A), (w, h), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=float(zi.min()))
            for zi, A in zip(z, As)
        ])
        return scores, maps
