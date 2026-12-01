"""Run every tabular method on SECOM with the same protocol as the image methods.

    python scripts/evaluate_tabular.py [--methods limits pca ...]

fit (passes) -> learn | val -> choose hyperparameters | calib (passes) -> thresholds
| test (strictly later in time) -> every reported number.

Writes:
    results/tabular/main.csv      one row per method and FRR target
    results/tabular/tuning.csv    val AUROC of every hyperparameter tried
    results/tabular/scores_<method>.csv   score of every val/calib/test unit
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
from sklearn.metrics import average_precision_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from anomaly.config import load_config  # noqa: E402
from anomaly.evaluation import FRR_TARGETS, upsert_csv  # noqa: E402
from anomaly.metrics import image_auroc, operating_point, threshold_at_frr, wilson_ci  # noqa: E402
from anomaly.seed import seed_everything  # noqa: E402
from anomaly.tabular.data import Preprocessor, load_secom, time_split  # noqa: E402
from anomaly.tabular.methods import build  # noqa: E402

OUT = REPO / "results" / "tabular"


def grid(spec: dict) -> list[dict]:
    keys = sorted(spec)
    return [dict(zip(keys, v)) for v in itertools.product(*(spec[k] for k in keys))] or [{}]


def prepare(cfg: dict):
    tc = cfg["tabular"]
    X, y, t = load_secom(tc["data_root"])
    split = time_split(X, y, t, tc["dev_fraction"])
    pre = Preprocessor(tc["max_missing"], clip=tc["clip"]).fit(split["fit"].X)
    Z = {k: pre.transform(s.X) for k, s in split.items()}
    Z_raw = {k: pre.transform(s.X, clip=False) for k, s in split.items()}
    return split, pre, Z, Z_raw


def run(method: str, cfg: dict, split, Z, Z_raw) -> None:
    spec = cfg["tabular"]["methods"][method]
    if build(method).unclipped:
        Z = Z_raw
    tuning, best, best_auc = [], None, -1.0
    for params in grid(spec.get("grid", {})):
        seed_everything(cfg["seed"])
        t0 = time.perf_counter()
        model = build(method, **params).fit(Z["fit"])
        fit_s = time.perf_counter() - t0
        auc = image_auroc(model.score(Z["val"]), split["val"].y)
        tuning.append({"method": method, "params": json.dumps(params), "val_auroc": auc, "fit_seconds": fit_s})
        print(f"  {method:<12} {params}  val AUROC={auc:.3f}  fit {fit_s:.1f}s")
        if auc > best_auc:
            best, best_auc, best_params, best_fit = model, auc, params, fit_s
    upsert_csv(OUT / "tuning.csv", tuning, ["method", "params"])

    calib = best.score(Z["calib"])
    t0 = time.perf_counter()
    test = best.score(Z["test"])
    ms = 1000 * (time.perf_counter() - t0) / len(test)
    y = split["test"].y
    auroc, ap = image_auroc(test, y), float(average_precision_score(y, test))

    rows = []
    for frr in FRR_TARGETS:
        thr = threshold_at_frr(calib, frr)
        op = operating_point(test, y, thr)
        r_lo, r_hi = wilson_ci(op["tp"], op["tp"] + op["fn"])
        f_lo, f_hi = wilson_ci(op["fp"], op["fp"] + op["tn"])
        rows.append({"method": method, "params": json.dumps(best_params), "val_auroc": best_auc,
                     "auroc": auroc, "avg_precision": ap, "fail_rate": float(y.mean()),
                     "frr_target": frr, "threshold": thr,
                     "recall": op["recall"], "recall_lo": r_lo, "recall_hi": r_hi,
                     "frr": op["frr"], "frr_lo": f_lo, "frr_hi": f_hi,
                     "tp": op["tp"], "fn": op["fn"], "fp": op["fp"], "tn": op["tn"],
                     "n_fit": len(Z["fit"]), "n_calib": len(calib), "fit_seconds": best_fit,
                     "ms_per_unit": ms})
    upsert_csv(OUT / "main.csv", rows, ["method", "frr_target"])

    scores = pd.concat([pd.DataFrame({"split": k, "row": split[k].index, "time": split[k].time,
                                      "label": split[k].y, "score": s})
                        for k, s in (("val", best.score(Z["val"])), ("calib", calib), ("test", test))])
    scores.to_csv(OUT / f"scores_{method}.csv", index=False, float_format="%.5f")

    print(f"  -> {method} best {best_params}: test AUROC {auroc:.3f}  AP {ap:.3f} (chance {y.mean():.3f})")
    for r in rows:
        print(f"     FRR target {r['frr_target']:.0%}: caught {r['tp']}/{r['tp'] + r['fn']} "
              f"[{r['recall_lo']:.2f}-{r['recall_hi']:.2f}]  false rejects {r['fp']}/{r['fp'] + r['tn']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    split, pre, Z, Z_raw = prepare(cfg)
    print(f"{len(pre.keep)} measurements kept ({pre.n_dropped_missing} mostly missing, "
          f"{pre.n_dropped_constant} constant, {pre.n_dropped_mad0} mostly constant (MAD 0) on fit)")
    for k, s in split.items():
        print(f"  {k:<6} {len(s.y):4d} units, {s.y.sum():3d} fails")
    for m in args.methods or list(cfg["tabular"]["methods"]):
        run(m, cfg, split, Z, Z_raw)


if __name__ == "__main__":
    main()
