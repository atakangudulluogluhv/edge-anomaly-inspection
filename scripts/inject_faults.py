"""Controlled experiment: inject known faults into healthy test units and score every method.

    python scripts/inject_faults.py [--n-features 20 50 0] [--seeds 0 1 2 3 4]

--n-features: size of the measurement set. 0 = all usable measurements. Smaller
sizes are random "stations" built from correlated pairs (one per seed), see
inject.station_subset. Methods are refitted on each subset.

For each fault kind, every healthy (pass) test unit gets a faulty copy with one
known change. Each method (best hyperparameters from val, threshold at 5% FRR
from calib, exactly as in evaluate_tabular.py) is then scored on:
    detected    share of faulty copies above the threshold
    clean_frr   share of the original healthy units above it (the price)
    auroc       faulty copies vs their clean originals
    top1/top5   share of detected faulty units whose top-1 / top-5 measurement
                contributions include the changed measurement (or, for a
                correlation break, its partner): "does it point at the right
                sensor?"

Writes results/tabular/injection.csv (one row per size, method, fault kind and seed).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from anomaly.config import load_config  # noqa: E402
from anomaly.metrics import image_auroc, threshold_at_frr  # noqa: E402
from anomaly.seed import seed_everything  # noqa: E402
from anomaly.tabular.inject import attribution_hits, eligible_features, inject, station_subset  # noqa: E402
from anomaly.tabular.methods import build  # noqa: E402
from evaluate_tabular import OUT, prepare  # noqa: E402

KINDS = ("spike", "shift", "corr_break")


def best_params(method: str) -> dict:
    t = pd.read_csv(OUT / "tuning.csv").query("method == @method")
    return json.loads(t.sort_values("val_auroc", ascending=False).params.iloc[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-features", nargs="*", type=int, default=[20, 50, 0])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    clip = cfg["tabular"]["clip"]
    split, pre, Z, Z_raw = prepare(cfg)
    healthy = split["test"].y == 0
    feats_all = eligible_features(Z["fit"])
    print(f"{len(feats_all)} of {Z['fit'].shape[1]} measurements eligible; {healthy.sum()} healthy test units")
    params = {m: best_params(m) for m in cfg["tabular"]["methods"]}

    rows = []
    for k in args.n_features:
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            if k:
                cols = station_subset(Z["fit"], feats_all, k, rng)
                feats = np.arange(len(cols))              # every station measurement is eligible
            else:
                cols = np.arange(Z["fit"].shape[1])
                feats = feats_all
            zf, zc, zr = Z["fit"][:, cols], Z["calib"][:, cols], Z_raw["test"][healthy][:, cols]
            zfr, zcr = Z_raw["fit"][:, cols], Z_raw["calib"][:, cols]

            models = {}
            for m, p in params.items():
                seed_everything(cfg["seed"])
                model = build(m, **p)
                model.fit(zfr if model.unclipped else zf)
                models[m] = (model, threshold_at_frr(model.score(zcr if model.unclipped else zc), 0.05))

            for kind in KINDS:
                inj = inject(zr, kind, feats, rng, Z_fit=zf)
                done = inj.feature >= 0
                for m, (model, thr) in models.items():
                    prep = (lambda A: A) if model.unclipped else (lambda A: np.clip(A, -clip, clip))
                    clean, faulty = prep(zr[done]), prep(inj.Z[done])
                    s_clean, s_faulty = model.score(clean), model.score(faulty)
                    det = s_faulty > thr
                    row = {"n_features": len(cols), "method": m, "kind": kind, "seed": seed,
                           "n": int(done.sum()), "detected": float(det.mean()),
                           "clean_frr": float((s_clean > thr).mean()),
                           "auroc": image_auroc(np.r_[s_clean, s_faulty],
                                                np.r_[np.zeros(len(s_clean)), np.ones(len(s_faulty))])}
                    c = model.contributions(faulty)
                    for top in (1, 3):
                        if c is None or not det.any():
                            row[f"top{top}"] = float("nan")
                        else:
                            row[f"top{top}"] = float(attribution_hits(
                                c[det], inj.feature[done][det], inj.partner[done][det], top).mean())
                    rows.append(row)
            print(f"  done: {len(cols)} measurements, seed {seed}")
            if not k:
                break                                      # the full set does not depend on the seed

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "injection.csv", index=False, float_format="%.4f")
    summary = df.groupby(["n_features", "kind", "method"])[
        ["detected", "clean_frr", "auroc", "top1", "top3"]].mean()
    with pd.option_context("display.width", 140, "display.max_rows", 200,
                           "display.float_format", "{:.2f}".format):
        print(summary)


if __name__ == "__main__":
    main()
