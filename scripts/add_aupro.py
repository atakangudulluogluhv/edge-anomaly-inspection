"""Add the AUPRO column to results/main.csv from the saved test maps, without re-training.

    python scripts/add_aupro.py

New runs of evaluate.py compute AUPRO themselves; this is for rows written
before the metric existed. Maps come from results/scores/<method>_<category>_test_maps.npz.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from anomaly.config import load_config  # noqa: E402
from anomaly.data.split import load_split  # noqa: E402
from anomaly.evaluation import load_masks  # noqa: E402
from anomaly.metrics import aupro, pixel_auroc  # noqa: E402


def main() -> None:
    cfg = load_config(None)
    path = REPO / "results" / "main.csv"
    df = pd.read_csv(path)
    if "aupro" not in df.columns:
        df.insert(df.columns.get_loc("pixel_auroc") + 1, "aupro", np.nan)
    for (method, category), idx in df.groupby(["method", "category"]).groups.items():
        maps_file = REPO / "results" / "scores" / f"{method}_{category}_test_maps.npz"
        if not maps_file.exists():
            print(f"  {method}/{category}: no saved maps, skipped")
            continue
        maps = np.load(maps_file)["maps"].astype(np.float32)
        split = load_split(REPO / "splits" / f"{category}.json")
        masks = load_masks(split["test"], cfg["data_root"], cfg["image_size"])
        value = aupro(maps, masks)
        # Sanity check: the saved float16 maps should reproduce the stored pixel AUROC.
        p = pixel_auroc(maps, masks)
        df.loc[idx, "aupro"] = value
        print(f"  {method:<12} {category:<11} AUPRO {value:.3f}   pixel AUROC {p:.3f} "
              f"(stored {df.loc[idx, 'pixel_auroc'].iloc[0]:.3f})")
    df.to_csv(path, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
