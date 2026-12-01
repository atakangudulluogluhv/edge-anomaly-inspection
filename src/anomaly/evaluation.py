"""Shared evaluation: load split images, compute all metrics, write CSV rows.

The thresholds come from the calib scores; the metrics come from the test
scores. Nothing in here ever looks at test labels to choose anything.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data.mvtec import Sample, read_image, read_mask
from .metrics import (
    aupro,
    image_auroc,
    operating_point,
    per_defect_recall,
    pixel_auroc,
    threshold_at_frr,
    wilson_ci,
)

FRR_TARGETS = (0.01, 0.05)


def load_images(samples: list[Sample], root: str | Path, size: int) -> np.ndarray:
    root = Path(root)
    return np.stack([read_image(root / s.path, size) for s in samples])


def load_masks(samples: list[Sample], root: str | Path, size: int) -> np.ndarray:
    root = Path(root)
    return np.stack([read_mask(root / s.mask_path if s.mask_path else None, size) for s in samples])


def check_no_leak(split: dict[str, list[Sample]]) -> None:
    """Fail loudly if any image is in more than one split."""
    seen: dict[str, str] = {}
    for name, samples in split.items():
        for s in samples:
            if s.path in seen:
                raise RuntimeError(f"{s.path} is in both '{seen[s.path]}' and '{name}'")
            seen[s.path] = name


def summarise(test_samples: list[Sample], test_scores: np.ndarray, calib_scores: np.ndarray,
              maps: np.ndarray | None, masks: np.ndarray | None, base: dict) -> tuple[list[dict], list[dict]]:
    """Return (summary rows, per-defect rows). One summary row per FRR target."""
    labels = np.array([s.label for s in test_samples])
    types = [s.defect_type for s in test_samples]
    auroc = image_auroc(test_scores, labels)
    has_maps = maps is not None and masks is not None
    p_auroc = pixel_auroc(maps, masks) if has_maps else float("nan")
    p_aupro = aupro(maps, masks) if has_maps else float("nan")

    rows, defect_rows = [], []
    for frr in FRR_TARGETS:
        t = threshold_at_frr(calib_scores, frr)
        op = operating_point(test_scores, labels, t)
        r_lo, r_hi = wilson_ci(op["tp"], op["tp"] + op["fn"])
        f_lo, f_hi = wilson_ci(op["fp"], op["fp"] + op["tn"])
        rows.append({
            **base,
            "image_auroc": auroc, "pixel_auroc": p_auroc, "aupro": p_aupro,
            "frr_target": frr, "threshold": t,
            "recall": op["recall"], "recall_lo": r_lo, "recall_hi": r_hi,
            "frr": op["frr"], "frr_lo": f_lo, "frr_hi": f_hi,
            "tp": op["tp"], "fn": op["fn"], "fp": op["fp"], "tn": op["tn"],
            "n_calib": len(calib_scores),
        })
        for dtype, (k, n, rec) in per_defect_recall(test_scores, types, t).items():
            lo, hi = wilson_ci(k, n)
            defect_rows.append({**{k_: base[k_] for k_ in ("experiment", "method", "category")},
                                "frr_target": frr, "defect_type": dtype,
                                "caught": k, "total": n, "recall": rec, "recall_lo": lo, "recall_hi": hi})
    return rows, defect_rows


def upsert_csv(path: str | Path, rows: list[dict], keys: list[str]) -> pd.DataFrame:
    """Write rows to a CSV, replacing older rows with the same key values.

    Re-running one method on one category then updates only its own rows, and
    the results of other runs in the same file are kept.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        key_new = set(map(tuple, new[keys].astype(str).values))
        keep = ~old[keys].astype(str).apply(tuple, axis=1).isin(key_new)
        new = pd.concat([old[keep], new], ignore_index=True)
    new.to_csv(path, index=False, float_format="%.4f")
    return new
