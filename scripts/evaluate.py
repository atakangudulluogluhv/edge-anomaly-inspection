"""Fit a method on the 'fit' split, tune on 'val', set thresholds on 'calib', report on 'test'.

    python scripts/evaluate.py --method classical --categories metal_nut

Writes (rows for the same experiment/method/category are replaced, others kept):
    results/main.csv          one row per FRR target (1%, 5%)
    results/per_defect.csv    recall per defect type
    results/tuning.csv        validation AUROC of every hyperparameter tried
    results/scores/<method>_<category>.csv   score of every calib/val/test image
    docs/examples/<method>_<category>.png   a few anomaly maps
The last two get an _<experiment> suffix when the experiment is not 'main'.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from anomaly.config import load_config  # noqa: E402
from anomaly.data.split import load_split  # noqa: E402
from anomaly.evaluation import (  # noqa: E402
    check_no_leak, load_images, load_masks, summarise, upsert_csv,
)
from anomaly.methods import build_method  # noqa: E402
from anomaly.metrics import image_auroc, threshold_at_frr  # noqa: E402
from anomaly.seed import seed_everything  # noqa: E402
from anomaly.viz import panel, save_rgb  # noqa: E402


def grid(spec: dict) -> list[dict]:
    keys = sorted(spec)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(spec[k] for k in keys))]


def example_figure(samples, images, maps, masks, threshold, path):
    """First test image of each defect type plus the two highest-scoring good images."""
    picks, seen = [], set()
    for i, s in enumerate(samples):
        if s.label == 1 and s.defect_type not in seen:
            seen.add(s.defect_type)
            picks.append(i)
    goods = [i for i, s in enumerate(samples) if s.label == 0]
    goods = sorted(goods, key=lambda i: -maps[i].max())[:2]
    vmax = 2 * threshold if threshold > 0 else float(maps.max())
    rows = [panel(images[i], maps[i], threshold, masks[i],
                  f"{samples[i].defect_type}  score={maps[i].max():.2f}  thr={threshold:.2f}",
                  0.0, vmax) for i in picks + goods]
    path.parent.mkdir(parents=True, exist_ok=True)
    save_rgb(path, np.vstack(rows))


def run(method: str, category: str, cfg: dict, experiment: str) -> None:
    root, size = cfg["data_root"], cfg["image_size"]
    tag = f"{method}_{category}" + ("" if experiment == "main" else f"_{experiment}")
    split = load_split(REPO / "splits" / f"{category}.json")
    check_no_leak(split)
    imgs = {k: load_images(split[k], root, size) for k in ("fit", "calib", "val", "test")}
    val_labels = np.array([s.label for s in split["val"]])

    # 1) Hyperparameters: chosen on val only.
    tuning, best, best_auc = [], None, -1.0
    for params in grid(cfg[method].get("grid", {})) or [{}]:
        seed_everything(cfg["seed"])
        t0 = time.perf_counter()
        model = build_method(method, category, cfg, **params).fit(imgs["fit"])
        fit_s = time.perf_counter() - t0
        auc = image_auroc(model.score(imgs["val"])[0], val_labels)
        tuning.append({"experiment": experiment, "method": method, "category": category,
                       "params": json.dumps(params), "val_auroc": auc, "fit_seconds": fit_s})
        print(f"  [{category}] {params}  val AUROC={auc:.4f}  fit {fit_s:.1f}s")
        if auc > best_auc:
            best, best_auc, best_fit_s, best_params = model, auc, fit_s, params
    upsert_csv(REPO / "results" / "tuning.csv", tuning, ["experiment", "method", "category", "params"])

    # 2) Thresholds from calib, numbers from test.
    calib_scores, _ = best.score(imgs["calib"])
    val_scores, _ = best.score(imgs["val"])
    t0 = time.perf_counter()
    test_scores, test_maps = best.score(imgs["test"])
    ms_per_img = 1000 * (time.perf_counter() - t0) / len(imgs["test"])
    masks = load_masks(split["test"], root, size)

    base = {"experiment": experiment, "method": method, "category": category,
            "params": json.dumps(best_params), "val_auroc": best_auc, "n_fit": len(imgs["fit"]),
            "fit_seconds": best_fit_s, "ms_per_image": ms_per_img}
    rows, defect_rows = summarise(split["test"], test_scores, calib_scores, test_maps, masks, base)
    keys = ["experiment", "method", "category", "frr_target"]
    upsert_csv(REPO / "results" / "main.csv", rows, keys)
    upsert_csv(REPO / "results" / "per_defect.csv", defect_rows, keys + ["defect_type"])

    # 3) Per-image scores (for the failure gallery and any later re-analysis).
    score_rows = [{"split": name, "path": s.path, "label": s.label, "defect_type": s.defect_type,
                   "score": float(v)}
                  for name, samples, scores in (("calib", split["calib"], calib_scores),
                                                ("val", split["val"], val_scores),
                                                ("test", split["test"], test_scores))
                  for s, v in zip(samples, scores)]
    out = REPO / "results" / "scores"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(score_rows).to_csv(out / f"{tag}.csv", index=False, float_format="%.5f")
    np.savez_compressed(out / f"{tag}_test_maps.npz", maps=test_maps.astype(np.float16))

    t5 = threshold_at_frr(calib_scores, 0.05)
    example_figure(split["test"], imgs["test"], test_maps, masks, t5,
                   REPO / "docs" / "examples" / f"{tag}.png")

    print(f"\n  [{category}] best {best_params}")
    print(f"  image AUROC {rows[0]['image_auroc']:.4f}   pixel AUROC {rows[0]['pixel_auroc']:.4f}   "
          f"{ms_per_img:.1f} ms/image")
    for r in rows:
        print(f"  FRR target {r['frr_target']:.0%}: recall {r['recall']:.3f} "
              f"[{r['recall_lo']:.2f}-{r['recall_hi']:.2f}]  test FRR {r['frr']:.3f}  "
              f"(tp {r['tp']} fn {r['fn']} fp {r['fp']} tn {r['tn']})")
    for d in (d for d in defect_rows if d["frr_target"] == 0.05):
        print(f"    {d['defect_type']:<20} {d['caught']:>3}/{d['total']:<3} caught at 5% FRR")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--experiment", default="main")
    ap.add_argument("--image-size", type=int, default=None, help="needs its own --experiment name")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.image_size and args.image_size != cfg["image_size"]:
        if args.experiment == "main":
            ap.error("another image size needs its own --experiment name")
        cfg["image_size"] = args.image_size
    for cat in args.categories or cfg["categories"]:
        run(args.method, cat, cfg, args.experiment)


if __name__ == "__main__":
    main()
