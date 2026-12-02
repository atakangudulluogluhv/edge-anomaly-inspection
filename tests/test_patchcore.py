import numpy as np
import torch

from anomaly.methods.patchcore import PatchCore, greedy_coreset, nearest_distance


def test_coreset_keeps_the_rare_point_and_has_no_duplicates():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(500, 8, generator=g) * 0.01
    X[123] += 10
    idx = greedy_coreset(X, 20, g)
    assert 123 in idx.tolist() and len(set(idx.tolist())) == 20
    assert len(greedy_coreset(X, 1000, g)) == 500


def test_nearest_distance_matches_brute_force():
    g = torch.Generator().manual_seed(0)
    q, b = torch.randn(30, 5, generator=g), torch.randn(40, 5, generator=g)
    want = ((q[:, None] - b[None]) ** 2).sum(-1).sqrt().min(1).values
    torch.testing.assert_close(nearest_distance(q, b, chunk=7), want, atol=1e-4, rtol=1e-4)


def test_patchcore_interface_determinism_and_detection():
    # Random weights: no download in CI. The defect is a strong local change.
    rng = np.random.default_rng(0)
    good = rng.integers(110, 130, (8, 64, 64, 3), dtype=np.uint8)
    bad = good[:2].copy()
    bad[:, 24:40, 24:40] = 255

    def make():
        torch.manual_seed(0)
        return PatchCore(memory_size=100, device="cpu", pretrained=False).fit(good[:6])

    m = make()
    assert m.bank.shape[0] == 100
    s_good, maps = m.score(good[6:])
    s_bad, bad_maps = m.score(bad)
    assert maps.shape == (2, 64, 64)
    assert s_bad.min() > s_good.max()
    assert bad_maps[0, 24:40, 24:40].mean() > bad_maps[0, :8, :8].mean()
    np.testing.assert_allclose(make().score(bad)[0], s_bad, rtol=1e-5)
