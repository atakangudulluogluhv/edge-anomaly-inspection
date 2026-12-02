"""PatchCore (Roth et al., 2022): compare patch features with a memory bank of good patches.

Nothing is trained. A CNN pretrained on ImageNet turns every image patch into a
feature vector. The vectors of all good training images, thinned out to a
representative subset (coreset), are the memory bank. A test patch that is far
from every stored good patch is anomalous.

- **Layers 2 and 3 only.** Early layers see edges and colours, the last one is
  about ImageNet classes; the middle ones describe local texture and shape.
- **3x3 average pooling** lets each patch see its neighbours and makes it
  tolerant to small shifts.
- **No position is stored**, so rotated or shifted parts need no alignment. The
  price: a correct patch in the wrong place can look normal.
- **Greedy coreset:** repeatedly add the patch furthest from those already
  chosen. Rare good patches are kept; random sampling would drop them.
  Distances for the selection use a random projection, for speed.
- **`memory_size` is a fixed number of patches**, not a ratio, because it sets
  the memory and search time on the edge device directly.

Simplification against the paper: image score = maximum of the smoothed map,
without the neighbour re-weighting, so that "a pixel is over the threshold" and
"the image is rejected" are the same rule, as in the other methods.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..config import resolve_device
from .autoencoder import _to_tensor, gaussian_blur
from .base import AnomalyMethod

BACKBONES = {"resnet18": "ResNet18_Weights", "wide_resnet50_2": "Wide_ResNet50_2_Weights"}


class PatchFeatures(nn.Module):
    """(N, 3, H, W) in [0, 1] -> (N, C, H/8, W/8): pooled layer2 + upsampled layer3."""

    def __init__(self, backbone: str, pretrained: bool = True):
        super().__init__()
        import torchvision.models as tvm

        if backbone not in BACKBONES:
            raise ValueError(f"unknown backbone {backbone!r}")
        weights = getattr(tvm, BACKBONES[backbone]).IMAGENET1K_V1 if pretrained else None
        net = getattr(tvm, backbone)(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3 = net.layer2, net.layer3
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.eval().requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f2 = self.layer2(self.stem((x - self.mean) / self.std))
        f3 = self.layer3(f2)
        f2, f3 = (F.avg_pool2d(f, 3, 1, 1) for f in (f2, f3))
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], 1)


def greedy_coreset(X: torch.Tensor, k: int, gen: torch.Generator, proj_dim: int = 128) -> torch.Tensor:
    """Indices of k rows chosen by farthest-point sampling (all rows if k >= len(X))."""
    n, d = X.shape
    if k >= n:
        return torch.arange(n, device=X.device)
    if d > proj_dim:
        P = torch.randn(d, proj_dim, generator=gen, device=X.device) / proj_dim ** 0.5
        X = X @ P
    idx = torch.empty(k, dtype=torch.long, device=X.device)
    idx[0] = torch.randint(n, (1,), generator=gen, device=X.device)
    dist = ((X - X[idx[0]]) ** 2).sum(1)
    for i in range(1, k):
        idx[i] = dist.argmax()
        dist = torch.minimum(dist, ((X - X[idx[i]]) ** 2).sum(1))
    return idx


def nearest_distance(q: torch.Tensor, bank: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    """(Q,) Euclidean distance of each query row to its nearest bank row."""
    return torch.cat([torch.cdist(c, bank, compute_mode="use_mm_for_euclid_dist").min(1).values
                      for c in q.split(chunk)])


class PatchCore(AnomalyMethod):
    name = "patchcore"

    def __init__(self, backbone: str = "resnet18", memory_size: int = 10000,
                 max_candidates: int = 200_000, map_blur_sigma: float = 4.0, batch_size: int = 16,
                 device: str = "auto", score_device: str = "cpu", seed: int = 0,
                 pretrained: bool = True):
        self.backbone, self.memory_size, self.max_candidates = backbone, memory_size, max_candidates
        self.map_blur_sigma, self.batch_size, self.seed = map_blur_sigma, batch_size, seed
        self.device, self.score_device = resolve_device(device), resolve_device(score_device)
        self.pretrained = pretrained
        self.bank: torch.Tensor | None = None

    @torch.no_grad()
    def fit(self, images: np.ndarray) -> "PatchCore":
        dev = self.device
        gen = torch.Generator(device=dev).manual_seed(self.seed)
        net = PatchFeatures(self.backbone, self.pretrained).to(dev)
        # A random subset of every image's patches bounds GPU memory at high resolution.
        per_image = max(1, self.max_candidates // len(images))
        feats = []
        for i in range(0, len(images), self.batch_size):
            f = net(_to_tensor(images[i:i + self.batch_size]).to(dev)).flatten(2).transpose(1, 2)
            for p in f:
                feats.append(p[torch.randperm(len(p), generator=gen, device=dev)[:per_image]])
        X = torch.cat(feats)
        self.bank = X[greedy_coreset(X, self.memory_size, gen)].to(self.score_device)
        self.net = net.to(self.score_device)
        return self

    @torch.no_grad()
    def score(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.bank is None:
            raise RuntimeError("call fit() first")
        maps = []
        for i in range(0, len(images), self.batch_size):
            x = _to_tensor(images[i:i + self.batch_size]).to(self.score_device)
            f = self.net(x)
            n, c, h, w = f.shape
            d = nearest_distance(f.permute(0, 2, 3, 1).reshape(-1, c), self.bank).view(n, 1, h, w)
            m = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
            maps.append(gaussian_blur(m, self.map_blur_sigma).squeeze(1).cpu())
        maps = torch.cat(maps).numpy().astype(np.float32)
        return maps.reshape(len(maps), -1).max(axis=1), maps
