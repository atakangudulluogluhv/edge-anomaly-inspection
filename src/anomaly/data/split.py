"""Split protocol (fixed seed, written to splits/<category>.json and committed).

    official train/good -> fit   (1 - calib_fraction)  used to train the models
                        -> calib (calib_fraction)      used ONLY to set thresholds
    official test       -> val   (val_fraction per defect type, and of good)
                                                       used ONLY to pick hyperparameters
                        -> test  (the rest)            used ONLY for reported numbers

Why calib comes from train and not from val: the official test split has only
22-60 good images per category. A threshold at a 1% false-reject rate set on
~15 images is just "the max score seen". A factory would also set the threshold
on a fresh batch of good parts, not on parts it has seen defects for.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .mvtec import Sample, list_category

SPLIT_NAMES = ("fit", "calib", "val", "test")


def _take(items: list, frac: float, rng: np.random.Generator) -> tuple[list, list]:
    """Shuffle items and split into (first, rest) with round(frac*n) items in first.

    If there are at least 2 items, both parts get at least 1, so every defect
    type shows up in both val and test.
    """
    idx = rng.permutation(len(items))
    n = len(items)
    k = int(round(frac * n))
    if n >= 2:
        k = min(max(k, 1), n - 1)
    first = sorted((items[i] for i in idx[:k]), key=lambda s: s.path)
    rest = sorted((items[i] for i in idx[k:]), key=lambda s: s.path)
    return first, rest


def make_split(
    train: list[Sample],
    test: list[Sample],
    calib_fraction: float,
    val_fraction: float,
    seed: int,
) -> dict[str, list[Sample]]:
    # One generator per call, with the groups always processed in sorted order,
    # so the result depends only on (file list, fractions, seed).
    rng = np.random.default_rng(seed)
    calib, fit = _take(sorted(train, key=lambda s: s.path), calib_fraction, rng)

    by_type: dict[str, list[Sample]] = defaultdict(list)
    for s in test:
        by_type[s.defect_type].append(s)
    val, held_out = [], []
    for dtype in sorted(by_type):
        v, t = _take(sorted(by_type[dtype], key=lambda s: s.path), val_fraction, rng)
        val += v
        held_out += t

    return {"fit": fit, "calib": calib, "val": val, "test": held_out}


def save_split(split: dict[str, list[Sample]], path: str | Path, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {"meta": meta, **{k: [s.to_dict() for s in split[k]] for k in SPLIT_NAMES}}
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")


def load_split(path: str | Path) -> dict[str, list[Sample]]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: [Sample.from_dict(x) for x in d[k]] for k in SPLIT_NAMES}


def build_and_save(root, category, calib_fraction, val_fraction, seed, out_dir) -> dict:
    train, test = list_category(root, category)
    split = make_split(train, test, calib_fraction, val_fraction, seed)
    meta = {
        "category": category,
        "seed": seed,
        "calib_fraction": calib_fraction,
        "val_fraction": val_fraction,
    }
    save_split(split, Path(out_dir) / f"{category}.json", meta)
    return split
