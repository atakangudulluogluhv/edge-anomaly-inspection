"""Autoencoder on tiny synthetic images, CPU only; runs in a few seconds."""
import math

import numpy as np
import pytest
import torch

from anomaly.methods.autoencoder import (
    ConvAE, ConvAutoencoder, error_map, gaussian_blur, random_rotate, ssim_map,
)

S = 64


def test_shapes():
    model = ConvAE(S, latent_dim=8)
    x = torch.rand(2, 3, S, S)
    y = model(x)
    assert y.shape == x.shape
    assert float(y.min()) >= 0 and float(y.max()) <= 1


def test_size_must_be_multiple_of_32():
    with pytest.raises(ValueError):
        ConvAE(100, 8)


def test_ssim_identical_is_one_and_noise_is_lower():
    x = torch.rand(1, 3, S, S)
    assert torch.allclose(ssim_map(x, x), torch.ones(1, S, S), atol=1e-4)
    noisy = (x + 0.2 * torch.randn_like(x)).clamp(0, 1)
    assert float(ssim_map(x, noisy).mean()) < 0.9


def test_blur_keeps_constant_image():
    x = torch.full((1, 1, S, S), 0.3)
    assert torch.allclose(gaussian_blur(x, 2.0), x, atol=1e-6)


def test_rotation_keeps_centred_disc():
    # Any rotation about the centre must leave a centred disc (almost) unchanged.
    yy, xx = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")
    disc = (((yy - S / 2 + 0.5) ** 2 + (xx - S / 2 + 0.5) ** 2) < (S / 4) ** 2).float()
    x = disc.expand(4, 3, S, S).contiguous()
    out = random_rotate(x, torch.Generator().manual_seed(0))
    assert float((out - x).abs().mean()) < 0.01


def test_error_map_rejects_unknown_loss():
    x = torch.rand(1, 3, S, S)
    with pytest.raises(ValueError):
        error_map(x, x, "l1")


def _images(n, seed):
    """Smooth bright square on dark background, slightly varying brightness."""
    rng = np.random.default_rng(seed)
    imgs = np.full((n, S, S, 3), 30, np.uint8)
    for i in range(n):
        imgs[i, 16:48, 16:48] = 180 + rng.integers(-10, 10)
    return imgs


@pytest.mark.parametrize("loss", ["mse", "ssim"])
def test_defect_scores_higher_than_good(loss):
    good = _images(16, 0)
    ae = ConvAutoencoder(loss=loss, latent_dim=16, epochs=60, lr=3e-3, batch_size=8,
                         map_blur_sigma=1.0, device="cpu", score_device="cpu", seed=0)
    ae.fit(good)
    assert ae.loss_history[-1] < ae.loss_history[0]

    test_good = _images(4, 1)
    bad = test_good.copy()
    bad[:, 24:32, 24:32] = 0  # a dark hole in the square
    s_good, maps = ae.score(test_good)
    s_bad, _ = ae.score(bad)
    assert maps.shape == (4, S, S)
    assert s_bad.min() > s_good.max()
    assert ae.reconstruct(bad).shape == bad.shape


def test_fit_is_reproducible():
    imgs = _images(8, 0)
    kw = dict(loss="mse", latent_dim=8, epochs=3, batch_size=4, device="cpu", seed=0)
    a = ConvAutoencoder(**kw).fit(imgs).score(imgs)[0]
    b = ConvAutoencoder(**kw).fit(imgs).score(imgs)[0]
    assert np.allclose(a, b)
    assert not math.isnan(a[0])
