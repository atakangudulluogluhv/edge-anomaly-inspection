"""Index the MVTec AD folder layout and load images.

The folder layout per category is:
    <root>/<cat>/train/good/*.png
    <root>/<cat>/test/<defect_type>/*.png        (defect_type 'good' = OK part)
    <root>/<cat>/ground_truth/<defect_type>/<stem>_mask.png

This module only uses numpy and OpenCV. The torch Dataset is in
anomaly.data.dataset, so listing files and making splits work without torch.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

GOOD = "good"


@dataclass(frozen=True)
class Sample:
    path: str               # relative to data_root, with forward slashes
    label: int              # 0 = good, 1 = defect
    defect_type: str        # 'good' or the defect folder name
    mask_path: str | None   # relative to data_root, None for good images

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Sample":
        return Sample(**d)


def _rel(p: Path, root: Path) -> str:
    # Relative POSIX paths, so the committed split files work on every OS.
    return p.relative_to(root).as_posix()


def list_category(root: str | Path, category: str) -> tuple[list[Sample], list[Sample]]:
    """Return (train_samples, test_samples) for one category, sorted by path."""
    root = Path(root)
    cat_dir = root / category
    if not cat_dir.is_dir():
        raise FileNotFoundError(
            f"{cat_dir} not found. Run scripts/download.py or set ANOMALY_DATA_ROOT."
        )

    train = [
        Sample(_rel(p, root), 0, GOOD, None)
        for p in sorted((cat_dir / "train" / GOOD).glob("*.png"))
    ]

    test: list[Sample] = []
    for defect_dir in sorted(d for d in (cat_dir / "test").iterdir() if d.is_dir()):
        dtype = defect_dir.name
        for p in sorted(defect_dir.glob("*.png")):
            if dtype == GOOD:
                test.append(Sample(_rel(p, root), 0, GOOD, None))
            else:
                mask = cat_dir / "ground_truth" / dtype / f"{p.stem}_mask.png"
                if not mask.exists():
                    raise FileNotFoundError(f"Missing mask for {p}: expected {mask}")
                test.append(Sample(_rel(p, root), 1, dtype, _rel(mask, root)))

    if not train or not test:
        raise RuntimeError(f"No images found under {cat_dir}; folder layout looks wrong.")
    return train, test


def read_image(path: str | Path, size: int | None = None) -> np.ndarray:
    """Read an image as RGB uint8 (H, W, 3).

    Uses np.fromfile + imdecode because cv2.imread fails silently on Windows
    paths that contain non-ASCII characters.
    """
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)  # grayscale categories become 3 channels
    if img is None:
        raise IOError(f"Could not decode image {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if size is not None:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def read_mask(path: str | Path | None, size: int) -> np.ndarray:
    """Read a binary mask as uint8 {0,1}, shape (size, size). Good images get all zeros."""
    if path is None:
        return np.zeros((size, size), dtype=np.uint8)
    buf = np.fromfile(str(path), dtype=np.uint8)
    m = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise IOError(f"Could not decode mask {path}")
    # Nearest-neighbour resizing keeps the mask binary (no blended edge values).
    m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
    return (m > 127).astype(np.uint8)
