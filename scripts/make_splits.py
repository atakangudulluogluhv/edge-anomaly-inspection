"""Make the fixed fit/calib/val/test splits and write splits/<category>.json.

    python scripts/make_splits.py

The JSON files are small and are committed, so every experiment (and anyone
re-running the repo) uses exactly the same images in each split.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from anomaly.config import load_config  # noqa: E402
from anomaly.data.split import SPLIT_NAMES, build_and_save  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=str(REPO / "splits"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    sp = cfg["split"]

    for cat in cfg["categories"]:
        split = build_and_save(
            cfg["data_root"], cat, sp["calib_fraction"], sp["val_fraction"], cfg["seed"], args.out
        )
        print(f"\n== {cat} ==  " + "  ".join(f"{k}={len(split[k])}" for k in SPLIT_NAMES))
        val_c = Counter(s.defect_type for s in split["val"])
        test_c = Counter(s.defect_type for s in split["test"])
        print(f"  {'defect type':<20}{'val':>5}{'test':>6}")
        for t in sorted(set(val_c) | set(test_c)):
            print(f"  {t:<20}{val_c[t]:>5}{test_c[t]:>6}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
