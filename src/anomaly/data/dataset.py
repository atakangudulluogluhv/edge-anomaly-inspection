"""torch Dataset over a list of Samples (kept separate so mvtec.py has no torch dependency)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset

from .mvtec import Sample, read_image, read_mask

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class AnomalyDataset(Dataset):
    """Returns dict(image=float tensor (3,H,W), mask=(H,W) uint8, label, defect_type, path).

    normalize=True applies ImageNet mean/std (needed for pretrained backbones).
    transform (optional) is applied to the uint8 RGB image BEFORE normalisation;
    the lighting-robustness experiment uses it to darken or shadow test images.
    """

    def __init__(
        self,
        samples: list[Sample],
        data_root: str | Path,
        image_size: int = 256,
        normalize: bool = True,
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        self.samples = samples
        self.root = Path(data_root)
        self.size = image_size
        self.normalize = normalize
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        s = self.samples[i]
        img = read_image(self.root / s.path, self.size)
        if self.transform is not None:
            img = self.transform(img)
        x = img.astype(np.float32) / 255.0
        if self.normalize:
            x = (x - IMAGENET_MEAN) / IMAGENET_STD
        mask = read_mask(self.root / s.mask_path if s.mask_path else None, self.size)
        return {
            "image": torch.from_numpy(x.transpose(2, 0, 1).copy()),
            "mask": torch.from_numpy(mask),
            "label": s.label,
            "defect_type": s.defect_type,
            "path": s.path,
        }
