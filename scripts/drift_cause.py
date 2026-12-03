"""Why is the false-reject rate of the stations above the 5% target? Time order or sample size?

    python scripts/drift_cause.py [--stations 20] [--shuffles 200]

Healthy units only, no injected faults. Per 20-measurement station (seed = station):
    ordered           fit -> calib -> test in production order (as everywhere else)
    shuffle_threshold same fitted model; calib and test units are pooled and redrawn at
                      random with the same sizes. Only the threshold sees mixed time.
    shuffle_all       fit, calib and test pooled and redrawn; preprocessing and model refitted.
The shuffled rates are near 5% in expectation by construction (exchangeable units); what
they give is the spread that calib size and test size alone can produce. Stations are
redrawn from the same units, so they are not independent evidence.

The measurements of a station are chosen on the ordered fit split and kept fixed.
Writes results/tabular/drift_cause.csv (one row per station, method and test window).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from anomaly.config import load_config  # noqa: E402
from anomaly.metrics import threshold_at_frr  # noqa: E402
from anomaly.tabular.inject import eligible_features, station_subset  # noqa: E402
from anomaly.tabular.methods import build  # noqa: E402
from evaluate_tabular import OUT, prepare  # noqa: E402

K, TARGET = 20, 0.05


def frr(calib: np.ndarray, test: np.ndarray) -> float:
    return float((test > threshold_at_frr(calib, TARGET)).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations", type=int, default=20)
    ap.add_argument("--shuffles", type=int, default=200)
    args = ap.parse_args()
    cfg = load_config(None)
    tc = cfg["tabular"]
    split, pre, Z, Z_raw = prepare(cfg)
    healthy = split["test"].y == 0
    windows = {"all": slice(None), "first_200": slice(0, 200), "rest": slice(200, None)}
    n_fit, n_cal = len(Z["fit"]), len(Z["calib"])
    X_all = np.concatenate([split["fit"].X, split["calib"].X, split["test"].X[healthy]])

    # shuffle_all: the same draws for every station and method
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(args.shuffles):
        p = rng.permutation(len(X_all))
        X = X_all[p][:, pre.keep]
        # A measurement can have MAD 0 in a shuffled fit; eligible ones are checked below.
        med = np.nanmedian(X[:n_fit], 0)
        mad = 1.4826 * np.nanmedian(np.abs(X[:n_fit] - med), 0)
        draws.append((X, med, mad))

    rows = []
    for st in range(args.stations):
        cols = station_subset(Z["fit"], eligible_features(Z["fit"]), K, np.random.default_rng(st))
        for m in ("limits", "mahalanobis"):
            model = build(m)
            src = Z_raw if model.unclipped else Z
            model.fit(src["fit"][:, cols])
            sc, sm = model.score(src["calib"][:, cols]), model.score(src["test"][healthy][:, cols])
            all_s = []
            for X, med, mad in draws:
                if (mad[cols] <= 1e-8).any():
                    continue
                z = (np.where(np.isnan(X[:, cols]), med[cols], X[:, cols]) - med[cols]) / mad[cols]
                if not model.unclipped:
                    z = np.clip(z, -tc["clip"], tc["clip"])
                s = build(m).fit(z[:n_fit]).score(z[n_fit:])
                all_s.append((s[:n_cal], s[n_cal:]))
            rp = np.random.default_rng(1000 + st)
            for w, sl in windows.items():
                test = sm[sl]
                n = len(test)
                base = frr(sc, test)
                pool = np.concatenate([sc, test])
                a = np.array([frr(q[:n_cal], q[n_cal:]) for q in
                              (rp.permutation(pool) for _ in range(args.shuffles))])
                b = np.array([frr(c, t[:n]) for c, t in all_s])
                rows.append({"station": st, "method": m, "window": w, "n_test": n, "ordered": base,
                             "shuffle_threshold": a.mean(), "thr_lo": np.quantile(a, .025),
                             "thr_hi": np.quantile(a, .975), "thr_p": (1 + (a >= base).sum()) / (1 + len(a)),
                             "shuffle_all": b.mean(), "all_lo": np.quantile(b, .025),
                             "all_hi": np.quantile(b, .975), "all_p": (1 + (b >= base).sum()) / (1 + len(b)),
                             "n_shuffle_all": len(b)})
        print("station", st, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "drift_cause.csv", index=False, float_format="%.4f", lineterminator="\n")
    print(d.groupby(["method", "window"]).agg(
        n_test=("n_test", "first"), ordered=("ordered", "median"), o_min=("ordered", "min"), o_max=("ordered", "max"),
        thr=("shuffle_threshold", "median"), thr_hi=("thr_hi", "median"), thr_sig=("thr_p", lambda p: (p < .05).sum()),
        all=("shuffle_all", "median"), all_hi=("all_hi", "median"), all_sig=("all_p", lambda p: (p < .05).sum()),
        n_draws=("n_shuffle_all", "min")).round(3).to_string())
    print(d[d.station == 0].round(3).to_string())


if __name__ == "__main__":
    main()
