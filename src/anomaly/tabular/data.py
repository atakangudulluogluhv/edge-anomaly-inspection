"""SECOM end-of-line measurements: loading, time-ordered split, preprocessing.

SECOM (UCI): 1567 production units from a semiconductor line, 590 anonymised
sensor/process measurements each, a pass/fail label from in-house line testing
and a timestamp. Rows are already in time order (July to October 2008).

Why the split is ordered in time and not random:
a model on a line is trained on the past and used on the future. A random split
puts later units in the training set, which hides drift and makes the numbers
look better than they will be in production.

    first `dev_fraction` of rows (by time)          | the rest
    passes: fit (oldest) | val_good | calib (newest) | test: every unit, pass and fail
    fails:  val_fail                                 |

- fit:   passes only. The methods learn "healthy" from these.
- calib: passes only, the newest ones before test. Thresholds at 1% / 5% FRR.
- val:   passes + fails from the development period. Hyperparameters only.
- test:  everything after the development period. Every reported number.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Split:
    X: np.ndarray          # (N, F) raw measurements, NaN = missing
    y: np.ndarray          # (N,) 0 = pass, 1 = fail
    time: np.ndarray       # (N,) datetime64
    index: np.ndarray      # (N,) row number in the original file


def load_secom(root: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return X (1567, 590) float with NaN, y (0 pass / 1 fail), time (datetime64)."""
    root = Path(root)
    X = pd.read_csv(root / "secom.data", sep=r"\s+", header=None, na_values="NaN").to_numpy(float)
    lab = pd.read_csv(root / "secom_labels.data", sep=" ", header=None, names=["label", "time"])
    y = (lab["label"].to_numpy() == 1).astype(int)          # file: -1 pass, 1 fail
    t = pd.to_datetime(lab["time"], format="%d/%m/%Y %H:%M:%S").to_numpy()
    if len(X) != len(y):
        raise ValueError(f"{len(X)} measurement rows but {len(y)} labels")
    if not np.all(np.diff(t.astype("int64")) >= 0):
        raise ValueError("rows are expected to be in time order")
    return X, y, t


def time_split(X, y, t, dev_fraction: float = 0.6,
               fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)) -> dict[str, Split]:
    """fit / val / calib / test as described in the module docstring. No randomness."""
    n = len(y)
    n_dev = int(round(dev_fraction * n))
    rows = np.arange(n)
    dev, test = rows[:n_dev], rows[n_dev:]
    dev_pass, dev_fail = dev[y[dev] == 0], dev[y[dev] == 1]

    f_fit, f_val, _ = fractions
    a = int(round(f_fit * len(dev_pass)))
    b = int(round((f_fit + f_val) * len(dev_pass)))
    parts = {
        "fit": dev_pass[:a],
        "val": np.sort(np.concatenate([dev_pass[a:b], dev_fail])),
        "calib": dev_pass[b:],
        "test": test,
    }
    out = {k: Split(X[i], y[i], t[i], i) for k, i in parts.items()}
    check_no_leak(out)
    return out


def check_no_leak(split: dict[str, Split]) -> None:
    seen: dict[int, str] = {}
    for name, s in split.items():
        for i in s.index:
            if int(i) in seen:
                raise RuntimeError(f"row {i} is in both '{seen[int(i)]}' and '{name}'")
            seen[int(i)] = name
    if split["fit"].y.any() or split["calib"].y.any():
        raise RuntimeError("fit and calib must contain passes only")
    if split["test"].time.min() <= max(split[k].time.max() for k in ("fit", "val", "calib")):
        raise RuntimeError("test must lie strictly after the development period")


class Preprocessor:
    """Learned on the fit split only, then applied unchanged to every split.

    1. Drop features missing in more than `max_missing` of fit rows.
    2. Drop features that are (almost) constant on fit: they carry no
       information about healthy variation, and their std would be ~0.
    3. Fill missing values with the fit median.
    3b. Drop features with MAD = 0 on fit: more than half of the healthy
       values are identical, so their healthy variation is unknown. Found the
       hard way: m542-m545 report one fixed value until ~7 Sep 2008 and only
       then start to vary (a measurement-system change, not a fault). With a
       near-zero scale their normal variation afterwards became |z| ~ 13, the
       calib threshold rose to absorb it, and every method went blind to
       faults in all other measurements.
    4. Robust standardisation: (x - median) / (1.4826 * MAD), so one wild
       value in the training data does not inflate the scale. 1.4826 makes
       MAD equal to the std for normal data, so a value of 3 still means
       "3 sigma".

    5. Clip to +-`clip`. Some nearly-constant sensors jump to |z| ~ 1e5; without
       clipping one such glitch would dominate every distance-based score.
       10 sigma is still "extreme", so the unit is flagged, but one sensor
       cannot take over the whole score.

    Fitting any of these on all data (including test) would leak test
    statistics into the model.
    """

    def __init__(self, max_missing: float = 0.5, min_std: float = 1e-8, clip: float = 10.0):
        self.max_missing, self.min_std, self.clip = max_missing, min_std, clip

    def fit(self, X: np.ndarray) -> "Preprocessor":
        miss = np.isnan(X).mean(0)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns
            std = np.nanstd(X, 0)
        keep = np.where((miss <= self.max_missing) & (np.nan_to_num(std) > self.min_std))[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(X[:, keep], 0)
            mad = 1.4826 * np.nanmedian(np.abs(X[:, keep] - med), 0)
        ok = mad > self.min_std
        self.keep, self.median, self.scale = keep[ok], med[ok], mad[ok]
        self.n_dropped_missing = int((miss > self.max_missing).sum())
        self.n_dropped_mad0 = int((~ok).sum())
        self.n_dropped_constant = int(X.shape[1] - len(keep) - self.n_dropped_missing)
        return self

    def transform(self, X: np.ndarray, clip: bool = True) -> np.ndarray:
        Xk = X[:, self.keep]
        Xk = np.where(np.isnan(Xk), self.median, Xk)
        Z = (Xk - self.median) / self.scale
        return np.clip(Z, -self.clip, self.clip) if clip else Z

    def feature_names(self) -> list[str]:
        """Original column numbers, 0-based, as in the SECOM file."""
        return [f"m{j:03d}" for j in self.keep]
