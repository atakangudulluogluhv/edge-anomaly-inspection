import numpy as np
import pytest

from anomaly.tabular.data import Preprocessor, time_split
from anomaly.tabular.methods import METHODS, build


def _data(n=200, f=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, f))
    y = (rng.random(n) < 0.1).astype(int)
    t = np.datetime64("2008-07-01") + np.arange(n).astype("timedelta64[h]")
    return X, y, t


def test_time_split_is_ordered_and_one_class():
    X, y, t = _data()
    s = time_split(X, y, t, dev_fraction=0.6)
    assert s["fit"].y.sum() == 0 and s["calib"].y.sum() == 0
    assert s["test"].time.min() > max(s[k].time.max() for k in ("fit", "val", "calib"))
    # fit is oldest, calib newest among the development passes
    assert s["fit"].time.max() < s["calib"].time.min()
    assert sum(len(v.y) for v in s.values()) == len(y)
    assert s["val"].y.sum() == y[: int(round(0.6 * len(y)))].sum()


def test_preprocessor_uses_fit_statistics_only():
    X, y, t = _data()
    X[:, 2] = 5.0                       # constant -> dropped
    X[:150, 3] = np.nan                 # mostly missing -> dropped
    p = Preprocessor(max_missing=0.5).fit(X[:100])
    assert 2 not in p.keep and 3 not in p.keep
    shifted = X.copy()
    shifted[100:, 0] += 100             # a shift in later rows must not move the fit median
    p2 = Preprocessor(max_missing=0.5).fit(shifted[:100])
    np.testing.assert_allclose(p.median, p2.median)


def test_preprocessor_fills_missing_and_clips():
    X, *_ = _data()
    p = Preprocessor(clip=3.0).fit(X)
    Xn = X[:5].copy()
    Xn[0, 0] = np.nan
    Xn[1, 1] = 1e6
    Z = p.transform(Xn)
    assert not np.isnan(Z).any()
    assert Z[0, 0] == pytest.approx(0.0)        # NaN -> median -> z = 0
    assert Z[1, 1] == 3.0
    assert p.transform(Xn, clip=False)[1, 1] > 1e5


@pytest.mark.parametrize("name", sorted(METHODS))
def test_methods_rank_a_correlation_break_or_outlier_higher(name):
    """Fit on correlated healthy data; an obvious outlier must score above healthy units."""
    rng = np.random.default_rng(0)
    base = rng.normal(size=(400, 1))
    Z = np.hstack([base + 0.1 * rng.normal(size=(400, 1)) for _ in range(5)])
    params = {"epochs": 30} if name == "autoencoder" else {}
    m = build(name, **params).fit(Z)
    healthy = m.score(Z[:50])
    bad = Z[:1].copy()
    bad[0, 0] += 8
    if name == "iforest":
        # Known limitation: random splits are drawn inside the training range, so a
        # value far beyond it is no more isolated than the most extreme training
        # unit, and axis-parallel splits barely see a broken correlation. Only
        # require it to rank above a typical healthy unit.
        assert m.score(bad)[0] > np.median(healthy)
    else:
        assert m.score(bad)[0] > np.percentile(healthy, 95)
    c = m.contributions(bad)
    if c is not None:
        assert c.shape == bad.shape
        assert int(np.argmax(c[0])) == 0, "contribution should point at the changed measurement"


# ---------- fault injection ----------

from anomaly.tabular.inject import attribution_hits, correlated_pairs, inject, station_subset  # noqa: E402


def _correlated(n=300, seed=0):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(n, 1)), rng.normal(size=(n, 1))
    return np.hstack([a, a + 0.1 * rng.normal(size=(n, 1)), b, -b + 0.1 * rng.normal(size=(n, 1))])


def test_spike_changes_exactly_one_measurement_by_the_given_size():
    Z = _correlated()
    inj = inject(Z, "spike", np.arange(4), np.random.default_rng(0), spike_sigma=8)
    d = inj.Z - Z
    assert ((d != 0).sum(1) == 1).all()
    np.testing.assert_allclose(np.abs(d[np.arange(len(Z)), inj.feature]), 8)


def test_corr_break_keeps_values_in_range_but_reverses_relation():
    Z = _correlated()
    inj = inject(Z, "corr_break", np.arange(4), np.random.default_rng(0), Z_fit=Z)
    done = np.where(inj.feature >= 0)[0]
    assert len(done) > 20
    for i in done:
        j, k = inj.feature[i], inj.partner[i]
        assert abs(inj.Z[i, j]) <= 3                         # marginally normal
        r = np.corrcoef(Z[:, j], Z[:, k])[0, 1]
        assert np.sign(inj.Z[i, j]) == -np.sign(r) * np.sign(Z[i, k])   # relation reversed


def test_correlated_pairs_and_station_subset():
    Z = _correlated()
    pairs = {tuple(p) for p in correlated_pairs(Z, np.arange(4), 0.9)}
    assert pairs == {(0, 1), (1, 0), (2, 3), (3, 2)}
    s = station_subset(Z, np.arange(4), 2, np.random.default_rng(0))
    assert tuple(s) in {(0, 1), (2, 3)}


def test_attribution_hits_counts_partner():
    contrib = np.array([[0.1, 5.0, 0.2], [3.0, 0.1, 0.2]])
    feature, partner = np.array([1, 2]), np.array([-1, 0])
    assert attribution_hits(contrib, feature, partner, top=1).tolist() == [True, True]
    assert attribution_hits(contrib, np.array([0, 2]), np.array([-1, -1]), top=1).tolist() == [False, False]


def test_ramp_ewma_and_first_alarm():
    from anomaly.tabular.drift import ewma, first_alarm, ramp

    r = ramp(10, onset=3, length=4, size=2.0)
    np.testing.assert_allclose(r, [0, 0, 0, 0.5, 1, 1.5, 2, 2, 2, 2])
    Z = np.random.default_rng(0).normal(size=(2, 10, 3))
    E, prev = ewma(Z, 0.2), np.zeros((2, 3))
    for t in range(10):                  # recursion, per stream
        prev = 0.8 * prev + 0.2 * Z[:, t]
        np.testing.assert_allclose(E[:, t], prev)
    later = Z.copy()
    later[:, 6:] += 100                  # causal: the future must not change the past
    np.testing.assert_allclose(ewma(later, 0.2)[:, :6], E[:, :6])
    np.testing.assert_array_equal(first_alarm(np.array([[0, 2, 3], [0, 0, 0]]), 1), [1, 3])
