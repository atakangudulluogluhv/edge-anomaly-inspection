"""Split tests on a fake MVTec folder made of empty files (no real data needed)."""
from collections import Counter

import pytest

from anomaly.data.mvtec import list_category
from anomaly.data.split import build_and_save, load_split, make_split

DEFECTS = {"good": 12, "scratch": 7, "bent": 5, "flip": 2}
N_TRAIN = 40


@pytest.fixture
def fake_root(tmp_path):
    cat = tmp_path / "metal_nut"
    (cat / "train" / "good").mkdir(parents=True)
    for i in range(N_TRAIN):
        (cat / "train" / "good" / f"{i:03d}.png").touch()
    for dtype, n in DEFECTS.items():
        (cat / "test" / dtype).mkdir(parents=True)
        if dtype != "good":
            (cat / "ground_truth" / dtype).mkdir(parents=True)
        for i in range(n):
            (cat / "test" / dtype / f"{i:03d}.png").touch()
            if dtype != "good":
                (cat / "ground_truth" / dtype / f"{i:03d}_mask.png").touch()
    return tmp_path


def _split(root, seed=0):
    train, test = list_category(root, "metal_nut")
    return make_split(train, test, calib_fraction=0.2, val_fraction=0.5, seed=seed)


def test_listing(fake_root):
    train, test = list_category(fake_root, "metal_nut")
    assert len(train) == N_TRAIN and all(s.label == 0 for s in train)
    assert Counter(s.defect_type for s in test) == DEFECTS
    assert all((s.mask_path is None) == (s.label == 0) for s in test)


def test_missing_mask_raises(fake_root):
    (fake_root / "metal_nut" / "ground_truth" / "bent" / "000_mask.png").unlink()
    with pytest.raises(FileNotFoundError):
        list_category(fake_root, "metal_nut")


def test_sizes_and_no_overlap(fake_root):
    sp = _split(fake_root)
    assert len(sp["calib"]) == 8 and len(sp["fit"]) == 32
    assert len(sp["val"]) + len(sp["test"]) == sum(DEFECTS.values())
    paths = [s.path for k in sp for s in sp[k]]
    assert len(paths) == len(set(paths)), "an image appears in two splits"


def test_calib_and_fit_are_good_only_and_from_train(fake_root):
    sp = _split(fake_root)
    for k in ("fit", "calib"):
        assert all(s.label == 0 and "/train/" in s.path for s in sp[k])
    for k in ("val", "test"):
        assert all("/test/" in s.path for s in sp[k])


def test_every_type_in_val_and_test(fake_root):
    sp = _split(fake_root)
    for k in ("val", "test"):
        assert set(s.defect_type for s in sp[k]) == set(DEFECTS)


def test_deterministic_with_seed(fake_root):
    a, b, c = _split(fake_root, 0), _split(fake_root, 0), _split(fake_root, 1)
    assert a == b
    assert a != c


def test_roundtrip_json(fake_root, tmp_path):
    sp = build_and_save(fake_root, "metal_nut", 0.2, 0.5, 0, tmp_path / "splits")
    assert load_split(tmp_path / "splits" / "metal_nut.json") == sp
