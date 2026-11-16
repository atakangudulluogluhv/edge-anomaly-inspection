"""Small OpenCV-only helpers to draw anomaly maps (no matplotlib needed, so this also runs on the Pi)."""
from __future__ import annotations

import cv2
import numpy as np


def heatmap(map_: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Map -> RGB uint8 using a fixed range, so colours mean the same across images."""
    x = np.clip((map_ - vmin) / max(vmax - vmin, 1e-8), 0, 1)
    return cv2.cvtColor(cv2.applyColorMap((x * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)


def panel(image: np.ndarray, map_: np.ndarray, threshold: float, mask: np.ndarray | None,
          title: str, vmin: float, vmax: float) -> np.ndarray:
    """One row: image (+ ground-truth outline in green) | heatmap | overlay with
    the thresholded region outlined in red."""
    img = image.copy()
    if mask is not None and mask.any():
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, (0, 255, 0), 1)
    hm = heatmap(map_, vmin, vmax)
    over = cv2.addWeighted(image, 0.6, hm, 0.4, 0)
    cnts, _ = cv2.findContours((map_ > threshold).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(over, cnts, -1, (255, 0, 0), 1)
    row = np.hstack([img, hm, over])
    bar = np.full((22, row.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, row])


def save_rgb(path, rgb: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise IOError(f"could not encode {path}")
    buf.tofile(str(path))  # tofile works with non-ASCII Windows paths, cv2.imwrite does not
