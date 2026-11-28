"""Convolutional autoencoder: learn to reconstruct good parts, flag what it cannot reconstruct.

Idea: the network is trained on good images only, so it learns to reproduce
good parts. A defect was never seen in training, so the reconstruction shows
the part "repaired" and the difference between input and reconstruction marks
the defect. This is the golden-image idea again, but "normal" is now a learned
model instead of one median image, so it does not need pixel-exact alignment.

Design choices:

- **Dense bottleneck.** The encoder ends in a single vector of `latent_dim`
  numbers. A purely convolutional bottleneck keeps spatial detail and tends to
  learn the identity map, which reconstructs defects too. A small vector
  forces the network to keep only what good parts have in common.
- **Loss: MSE or SSIM** (a hyperparameter). MSE compares pixel values, so it
  rewards blurry reconstructions and gives high error on every edge. SSIM
  compares local mean, contrast and structure, so it is less sensitive to
  small shifts and more sensitive to texture changes (Bergmann et al., 2019).
  The anomaly map uses the same measure as the loss.
- **Augmentation per category.** metal_nut and screw lie at any angle, so
  training images are rotated by a random angle. Flips are never used: the
  metal_nut defect "flip" is a mirrored nut, and a flipped training image
  would teach the network that a mirrored nut is normal. transistor gets no
  augmentation, for the same reason it gets no alignment in the classical
  method ("misplaced" is a change of position).
- **Trained on GPU, scored on CPU** (`score_device`), so ms/image in the
  results is the CPU number the edge device cares about.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import resolve_device
from .base import AnomalyMethod


# ---------------------------------------------------------------- network

def _down(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 4, 2, 1, bias=False),
                         nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2, inplace=True))


def _up(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.ConvTranspose2d(c_in, c_out, 4, 2, 1, bias=False),
                         nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2, inplace=True))


class ConvAE(nn.Module):
    """size -> size/32 with five stride-2 convs, then a dense bottleneck vector.

    For size 256: 3x256x256 -> 256x8x8 -> latent_dim -> 256x8x8 -> 3x256x256.
    """

    CHANNELS = (32, 64, 128, 256, 256)

    def __init__(self, size: int, latent_dim: int):
        super().__init__()
        if size % 32:
            raise ValueError(f"image size must be a multiple of 32, got {size}")
        ch = self.CHANNELS
        self.s = size // 32
        self.encoder = nn.Sequential(*[_down(a, b) for a, b in zip((3,) + ch[:-1], ch)])
        self.to_latent = nn.Linear(ch[-1] * self.s * self.s, latent_dim)
        self.from_latent = nn.Linear(latent_dim, ch[-1] * self.s * self.s)
        rev = ch[::-1]
        self.decoder = nn.Sequential(
            *[_up(a, b) for a, b in zip(rev[:-1], rev[1:])],
            nn.ConvTranspose2d(rev[-1], 3, 4, 2, 1),
            nn.Sigmoid(),  # images are in [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.to_latent(self.encoder(x).flatten(1))
        h = self.from_latent(z).view(x.shape[0], self.CHANNELS[-1], self.s, self.s)
        return self.decoder(h)


# ---------------------------------------------------------------- SSIM

def _gauss_kernel(sigma: float, device) -> torch.Tensor:
    r = int(math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    g = torch.exp(-t ** 2 / (2 * sigma ** 2))
    return g / g.sum()


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of (N, C, H, W), reflect padding (no dark border)."""
    if sigma <= 0:
        return x
    k = _gauss_kernel(sigma, x.device)
    c, r = x.shape[1], k.numel() // 2
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return x


def ssim_map(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.5) -> torch.Tensor:
    """Per-pixel SSIM of (N, C, H, W) images in [0, 1], averaged over channels -> (N, H, W).

    SSIM = luminance * contrast * structure, computed from local Gaussian-weighted
    means, variances and covariance (Wang et al., 2004). 1 means identical.
    """
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mx, my = gaussian_blur(x, sigma), gaussian_blur(y, sigma)
    vx = gaussian_blur(x * x, sigma) - mx * mx
    vy = gaussian_blur(y * y, sigma) - my * my
    cxy = gaussian_blur(x * y, sigma) - mx * my
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return s.mean(dim=1)


def error_map(x: torch.Tensor, recon: torch.Tensor, loss: str) -> torch.Tensor:
    """(N, H, W) per-pixel reconstruction error; same measure as the training loss."""
    if loss == "mse":
        return ((x - recon) ** 2).mean(dim=1)
    if loss == "ssim":
        return 1.0 - ssim_map(x, recon)
    raise ValueError(f"unknown loss {loss!r}")


# ---------------------------------------------------------------- augmentation

def random_rotate(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Rotate each image of the batch by a random angle about the centre.

    padding_mode='border' copies the edge pixels into the corners, like
    BORDER_REPLICATE in the classical method; black corners would be a pattern
    the network wastes capacity on.
    """
    a = torch.rand(x.shape[0], generator=gen, device=gen.device) * 2 * math.pi
    a = a.to(x.device)
    cos, sin, zero = torch.cos(a), torch.sin(a), torch.zeros_like(a)
    theta = torch.stack([torch.stack([cos, -sin, zero], 1), torch.stack([sin, cos, zero], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


# ---------------------------------------------------------------- method

def _to_tensor(images: np.ndarray) -> torch.Tensor:
    """uint8 (N, H, W, 3) -> float (N, 3, H, W) in [0, 1]."""
    return torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(255.0)


class ConvAutoencoder(AnomalyMethod):
    name = "autoencoder"

    def __init__(self, loss: str = "ssim", latent_dim: int = 128, augment: str = "none",
                 epochs: int = 300, lr: float = 1e-3, batch_size: int = 16,
                 map_blur_sigma: float = 4.0, device: str = "auto", score_device: str = "cpu",
                 seed: int = 0, verbose: bool = False):
        if augment not in ("none", "rotate"):
            raise ValueError(f"unknown augment {augment!r}")
        self.loss, self.latent_dim, self.augment = loss, latent_dim, augment
        self.epochs, self.lr, self.batch_size = epochs, lr, batch_size
        self.map_blur_sigma = map_blur_sigma
        self.device, self.score_device = resolve_device(device), resolve_device(score_device)
        self.seed, self.verbose = seed, verbose
        self.model: ConvAE | None = None
        self.loss_history: list[float] = []

    def fit(self, images: np.ndarray) -> "ConvAutoencoder":
        dev = self.device
        x_all = _to_tensor(images).to(dev)
        n = x_all.shape[0]
        gen = torch.Generator(device=dev).manual_seed(self.seed)
        torch.manual_seed(self.seed)  # weight initialisation
        model = ConvAE(images.shape[1], self.latent_dim).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        # Cosine decay: big steps first, small steps at the end, no manual schedule to tune.
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

        model.train()
        self.loss_history = []
        for epoch in range(self.epochs):
            perm = torch.randperm(n, generator=gen, device=dev)
            total = 0.0
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                if idx.numel() < 2:  # BatchNorm needs more than one sample
                    continue
                x = x_all[idx]
                if self.augment == "rotate":
                    x = random_rotate(x, gen)
                loss = error_map(x, model(x), self.loss).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += loss.item() * idx.numel()
            sched.step()
            self.loss_history.append(total / n)
            if self.verbose and (epoch % 50 == 0 or epoch == self.epochs - 1):
                print(f"    epoch {epoch:4d}  loss {self.loss_history[-1]:.5f}")

        self.model = model.eval().to(self.score_device)
        return self

    @torch.no_grad()
    def reconstruct(self, images: np.ndarray) -> np.ndarray:
        """uint8 reconstructions (N, H, W, 3), for figures."""
        out = []
        for i in range(0, len(images), self.batch_size):
            x = _to_tensor(images[i:i + self.batch_size]).to(self.score_device)
            out.append(self.model(x).cpu())
        r = torch.cat(out).permute(0, 2, 3, 1).numpy()
        return (np.clip(r, 0, 1) * 255).round().astype(np.uint8)

    @torch.no_grad()
    def score(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise RuntimeError("call fit() first")
        maps = []
        for i in range(0, len(images), self.batch_size):
            x = _to_tensor(images[i:i + self.batch_size]).to(self.score_device)
            m = error_map(x, self.model(x), self.loss).unsqueeze(1)
            # Smooth the map: single-pixel errors along edges are noise, defects are blobs.
            maps.append(gaussian_blur(m, self.map_blur_sigma).squeeze(1).cpu())
        maps = torch.cat(maps).numpy().astype(np.float32)
        return maps.reshape(len(maps), -1).max(axis=1), maps
