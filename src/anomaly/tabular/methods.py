"""Anomaly detectors for standardised measurement vectors (one row = one unit).

Every method learns from passes only and has the same interface:
    fit(Z)            Z: (N, F) standardised fit rows
    score(Z)          (N,) higher = more anomalous
    contributions(Z)  (N, F) how much each measurement adds to the score,
                      or None if the method cannot say. This is the
                      "which measurement?" answer an engineer needs.

From simple to complex:
    limits       today's practice: every measurement against its own band.
                 Score = largest |z|. One threshold on it = one +-k sigma band
                 for all measurements.
    mahalanobis  distance that knows the correlations between measurements:
                 catches units whose values are each normal but whose
                 combination is not.
    pca          classic multivariate SPC: SPE (Q statistic) = what the main
                 correlation structure of healthy units cannot explain.
    iforest      isolation forest: anomalies are isolated by fewer random splits.
    autoencoder  nonlinear version of PCA: reconstruction error of an MLP.
"""
from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest


class TabularMethod:
    name = "base"
    unclipped = False   # True: gets standardised values without the +-clip


    def fit(self, Z: np.ndarray) -> "TabularMethod":
        raise NotImplementedError

    def score(self, Z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def contributions(self, Z: np.ndarray) -> np.ndarray | None:
        return None


class Limits(TabularMethod):
    """Univariate limits, one band per measurement (today's practice).

    Each measurement j gets its own limit L_j = the `quantile` of |z_j| over the
    healthy fit units, i.e. its normal range. A unit's score is the largest
    |z_j| / L_j: score > 1 means some measurement left its own healthy range,
    and the calib threshold on the score widens or narrows all bands together
    to hit the target false-reject rate. Heavy-tailed sensors get wide bands,
    tight sensors narrow ones, as an engineer would set them.

    Uses unclipped values: with clipping, almost every unit has some
    measurement at the clip value and the max saturates.
    Contributions = |z_j| / L_j, so the top one is the measurement that is
    furthest outside (or closest to) its own limit.
    """
    name = "limits"
    unclipped = True

    def __init__(self, quantile: float = 0.995, floor: float = 1.0):
        self.quantile, self.floor = quantile, floor

    def fit(self, Z):
        self.L = np.maximum(np.quantile(np.abs(Z), self.quantile, axis=0), self.floor)
        return self

    def contributions(self, Z):
        return np.abs(Z) / self.L

    def score(self, Z):
        return self.contributions(Z).max(1)


class Mahalanobis(TabularMethod):
    """d^2 = z' P z with P the inverse covariance of the fit rows.

    444 measurements and 518 rows: the sample covariance is close to singular,
    so its inverse is noise. Ledoit-Wolf shrinks it towards a diagonal, with
    the amount chosen analytically.

    Contributions: d^2 = sum_j z_j (P z)_j, so term j is measurement j's share.
    A term can be negative (the value is less surprising given the others).
    """
    name = "mahalanobis"

    def fit(self, Z):
        lw = LedoitWolf().fit(Z)
        self.mean, self.P, self.shrinkage = lw.location_, lw.precision_, float(lw.shrinkage_)
        return self

    def contributions(self, Z):
        D = Z - self.mean
        return D * (D @ self.P)

    def score(self, Z):
        return self.contributions(Z).sum(1)


class PCASPE(TabularMethod):
    """Squared prediction error after projecting on the top principal components.

    Healthy units vary along a few correlated directions (the components). A
    fault that breaks the correlation leaves a residual outside that subspace.
    Contributions = squared residual per measurement (the classic SPE
    contribution plot).
    """
    name = "pca"

    def __init__(self, variance: float = 0.9):
        self.variance = variance

    def fit(self, Z):
        self.pca = PCA(n_components=self.variance, svd_solver="full").fit(Z)
        return self

    def contributions(self, Z):
        R = Z - self.pca.inverse_transform(self.pca.transform(Z))
        return R ** 2

    def score(self, Z):
        return self.contributions(Z).sum(1)


class IForest(TabularMethod):
    """Isolation forest. No per-measurement contributions (would need e.g. SHAP)."""
    name = "iforest"

    def __init__(self, max_features: float = 1.0, n_estimators: int = 300, seed: int = 0):
        self.max_features, self.n_estimators, self.seed = max_features, n_estimators, seed

    def fit(self, Z):
        self.model = IsolationForest(n_estimators=self.n_estimators, max_features=self.max_features,
                                     random_state=self.seed).fit(Z)
        return self

    def score(self, Z):
        return -self.model.score_samples(Z)


class MLPAutoencoder(TabularMethod):
    """F -> 128 -> latent -> 128 -> F, MSE, weight decay, CPU.

    With 518 rows an unconstrained AE can learn the identity map and then
    reconstructs faults as well as passes. The narrow latent layer, weight
    decay and a fixed small number of epochs keep it from doing that.
    Contributions = squared reconstruction error per measurement.
    """
    name = "autoencoder"

    def __init__(self, latent_dim: int = 16, epochs: int = 200, lr: float = 1e-3,
                 weight_decay: float = 1e-4, seed: int = 0):
        self.latent_dim, self.epochs, self.lr, self.wd, self.seed = latent_dim, epochs, lr, weight_decay, seed

    def fit(self, Z):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        F = Z.shape[1]
        self.net = nn.Sequential(
            nn.Linear(F, 128), nn.ReLU(), nn.Linear(128, self.latent_dim), nn.ReLU(),
            nn.Linear(self.latent_dim, 128), nn.ReLU(), nn.Linear(128, F))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        X = torch.as_tensor(Z, dtype=torch.float32)
        g = torch.Generator().manual_seed(self.seed)
        self.net.train()
        for _ in range(self.epochs):
            for idx in torch.randperm(len(X), generator=g).split(64):
                loss = ((self.net(X[idx]) - X[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def contributions(self, Z):
        import torch

        with torch.no_grad():
            X = torch.as_tensor(Z, dtype=torch.float32)
            return ((self.net(X) - X) ** 2).numpy().astype(np.float64)

    def score(self, Z):
        return self.contributions(Z).mean(1)


METHODS = {m.name: m for m in (Limits, Mahalanobis, PCASPE, IForest, MLPAutoencoder)}


def build(name: str, **params) -> TabularMethod:
    return METHODS[name](**params)
