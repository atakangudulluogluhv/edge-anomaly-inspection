"""Slow drift of one sensor: how early does each monitor alarm, at equal false alarms?

    python scripts/drift_experiment.py

Stations of 20 correlated measurements (as in inject_faults.py). One random
measurement drifts linearly to +-3 robust sigmas over 200 units, starting at
unit 100 of a 400-unit stream. Two backgrounds of healthy units:
    shuffled  calib + healthy test rows pooled, shuffled and split in two
              disjoint halves: reference and evaluation. Streams are drawn with
              replacement. No natural drift: an idealised control.
    real      reference = calib, stream = healthy test units in production
              order (first 400): what would happen on the line.

Same false-alarm budget for all monitors: the threshold is the 90% quantile of
the maximum statistic over 400-unit streams resampled from the reference, i.e.
a nominal 10% chance of any false alarm in a 400-unit stream. Parameters were
fixed in advance, not tuned.

Columns: fa_stream = share of clean streams with any alarm; fa_early = share of
drifting streams already alarmed before onset; detected = share of the other
streams that alarm after onset; excess = detected minus the share of the same
streams that alarm after onset WITHOUT the drift; delay / size_at_alarm =
medians, not detected counted as 300 units / 3 sigma.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from anomaly.config import load_config  # noqa: E402
from anomaly.tabular.drift import Monitors, first_alarm, ramp  # noqa: E402
from anomaly.tabular.inject import eligible_features, station_subset  # noqa: E402
from anomaly.tabular.methods import build  # noqa: E402
from evaluate_tabular import OUT, prepare  # noqa: E402

T, ONSET, LENGTH, SIZE, K, N_STREAMS, BUDGET = 400, 100, 200, 3.0, 20, 300, 0.10
LAMBDAS, SEEDS = (0.05, 0.2), range(5)


def main() -> None:
    cfg = load_config(None)
    split, _, Z, Z_raw = prepare(cfg)
    feats = eligible_features(Z["fit"])
    healthy = Z_raw["test"][split["test"].y == 0]
    offs = ramp(T, ONSET, LENGTH, SIZE)
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)

        def draw(A):
            return A[rng.integers(len(A), size=(N_STREAMS, T))]

        cols = station_subset(Z["fit"], feats, K, rng)
        limits = build("limits").fit(Z_raw["fit"][:, cols])
        maha = build("mahalanobis").fit(Z["fit"][:, cols])
        calib, test = Z_raw["calib"][:, cols], healthy[:, cols]
        pool = rng.permutation(np.vstack([calib, test]))
        half = len(pool) // 2
        for bg, ref, clean in (
                ("shuffled", pool[:half], draw(pool[half:])),
                ("real", calib, np.broadcast_to(test[:T], (N_STREAMS, T, len(cols))))):
            drifting = clean.copy()
            j = rng.integers(len(cols), size=N_STREAMS)
            sign = rng.choice([-1.0, 1.0], N_STREAMS)
            drifting[np.arange(N_STREAMS), :, j] += sign[:, None] * offs
            boot = draw(ref)
            for lam in LAMBDAS:
                mon = Monitors(limits, maha, ref, lam, cfg["tabular"]["clip"])
                s_boot, s_clean, s_drift = map(mon.statistics, (boot, clean, drifting))
                for name in s_boot:
                    memory = name in ("ewma", "mewma")
                    if not memory and lam != LAMBDAS[0]:
                        continue
                    thr = np.quantile(s_boot[name].max(1), 1 - BUDGET)
                    a = first_alarm(s_drift[name], thr)
                    ok = a >= ONSET
                    late_clean = s_clean[name][:, ONSET:].max(1) > thr
                    n_ok = int(ok.sum())
                    det = a[ok] < T
                    rows.append({
                        "background": bg, "monitor": f"{name}_{lam}" if memory else name, "seed": seed,
                        "fa_stream": float((s_clean[name].max(1) > thr).mean()),
                        "fa_early": float((~ok).mean()), "n_evaluable": n_ok,
                        "detected": det.mean() if n_ok else np.nan,
                        "excess": det.mean() - late_clean[ok].mean() if n_ok else np.nan,
                        "delay": np.median(a[ok] - ONSET) if n_ok else np.nan,
                        "size_at_alarm": np.median(offs[np.minimum(a[ok], T - 1)]) if n_ok else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "drift.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 160, "display.float_format", "{:.2f}".format,
                           "display.max_columns", 20):
        print(df.groupby(["background", "monitor"]).mean().drop(columns="seed"))
        print(df[df.background == "real"])


if __name__ == "__main__":
    main()
