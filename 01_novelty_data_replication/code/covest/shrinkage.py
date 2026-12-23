"""Static covariance estimators used by the WA-NL code: sample covariance and the analytical nonlinear shrinkage of
Ledoit and Wolf (2020, Ann. Statist. 48(5), 3043-3065), implemented from the formulas of that paper, and
quadratic-inverse shrinkage (QIS) of Ledoit and Wolf (2022, Bernoulli), ported from QIS.m / QIS.py of the covShrinkage
repositories (MIT License; see THIRD_PARTY_NOTICES.md), used only by dcc_nl.py.

Conventions:
  X is a (n x p) matrix, rows = observations, columns = variables.
  k=None  -> demean, effective sample size n-1
  k=0     -> no demeaning, effective sample size n
  k>=1    -> data already demeaned / residuals, effective sample size n-k
"""
from __future__ import annotations

import numpy as np


def _prepare(X, k):
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if k is None or (isinstance(k, float) and np.isnan(k)):
        X = X - X.mean(axis=0)
        k = 1
    return X, n - k, p


def _eig_sorted(S):
    S = (S + S.T) / 2.0
    lam, u = np.linalg.eigh(S)  # ascending
    return lam, u


def sample_cov(X, k=None):
    X, n, p = _prepare(X, k)
    return X.T @ X / n


def analytical_nl(X, k=None, return_eigs=False):
    """Ledoit-Wolf (2020) analytical nonlinear shrinkage (Frobenius / MV loss)."""
    X, n, p = _prepare(X, k)
    if n < 12:
        raise ValueError("effective sample size must be >= 12")
    S = X.T @ X / n
    lam_all, u = _eig_sorted(S)
    return _analytical_nl_from_eigs(lam_all, u, n, p, return_eigs)


_C_K = 3.0 / (4.0 * np.sqrt(5.0))          # Epanechnikov kernel K(u) = _C_K (1 - u^2/5)^+ on |u| <= sqrt(5)
_R5 = np.sqrt(5.0)


def _epan_density(u):
    """K(u)."""
    return _C_K * np.clip(1.0 - u * u / 5.0, 0.0, None)


def _epan_hilbert(u):
    """Hilbert transform of K, (1/pi) p.v. int K(t) / (t - u) dt  (Ledoit and Wolf 2020, Section 4.2):
    -3u / (10 pi) + (3 / (4 sqrt5 pi)) (1 - u^2/5) log|(sqrt5 - u) / (sqrt5 + u)|; at |u| = sqrt5 the second term
    vanishes."""
    lin = -0.3 / np.pi * u
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = (_C_K / np.pi) * (1.0 - u * u / 5.0) * np.log(np.abs((_R5 - u) / (_R5 + u)))
    return np.where(np.abs(u) == _R5, lin, lin + lg)


def _analytical_nl_from_eigs(lam_all, u, n, p, return_eigs=False):
    """Analytical nonlinear shrinkage of Ledoit and Wolf (2020, Ann. Statist. 48(5)), written from the formulas of
    the paper: kernel estimates of the limiting sample spectral density f and of its Hilbert transform Hf, with the
    Epanechnikov kernel and locally adaptive bandwidths h_j = h lambda_j, h = n^(-1/3), evaluated at the sample
    eigenvalues, and the shrunk eigenvalues
        p <= n:  d_i = lambda_i / [ (pi c lambda_i f_i)^2 + (1 - c - pi c lambda_i Hf_i)^2 ],   c = p / n,
        p >  n:  d_i = lambda_i / [ pi^2 lambda_i^2 (f_i^2 + Hf_i^2) ]  at the n positive eigenvalues, and at the
                 p - n null eigenvalues d_0 = 1 / (pi (p - n)/n Hf(0)), with Hf(0) in closed form.
    lam_all: all p eigenvalues in ascending order, u: the eigenvectors."""
    lam = lam_all[max(0, p - n):]                  # positive eigenvalues (min(p, n) of them), ascending
    h = n ** (-1.0 / 3.0)
    bw = h * lam                                   # bandwidth of the kernel centred at lambda_j
    z = (lam[:, None] - lam[None, :]) / bw[None, :]   # z[i, j] = (lambda_i - lambda_j) / h_j
    f = (_epan_density(z) / bw[None, :]).mean(axis=1)
    Hf = (_epan_hilbert(z) / bw[None, :]).mean(axis=1)
    c = p / n
    if p <= n:
        d = lam / ((np.pi * c * lam * f) ** 2 + (1.0 - c - np.pi * c * lam * Hf) ** 2)
    else:
        Hf0 = (0.3 / h ** 2 + _C_K / h * (1.0 - 0.2 / h ** 2) * np.log((1.0 + _R5 * h) / (1.0 - _R5 * h))) \
            * np.mean(1.0 / lam) / np.pi
        d0 = 1.0 / (np.pi * (p - n) / n * Hf0)
        d = np.r_[np.full(p - n, d0), lam / (np.pi ** 2 * lam ** 2 * (f ** 2 + Hf ** 2))]
    sigma = (u * d) @ u.T
    return (sigma, d) if return_eigs else sigma


def qis(X, k=None, return_eigs=False):
    """Ledoit-Wolf (2022) quadratic-inverse shrinkage."""
    X, n, p = _prepare(X, k)
    S = X.T @ X / n
    lam, u = _eig_sorted(S)
    lam = np.clip(lam, 0, None)
    c = p / n
    h = (min(c ** 2, 1 / c ** 2) ** 0.35) / p ** 0.35
    invlam = 1.0 / lam[max(0, p - n):]          # inverse non-null eigenvalues
    Lj = np.repeat(invlam[:, None], invlam.size, axis=1)   # Lj[i, j] = 1/lam_i
    Lj_i = Lj - Lj.T                                        # 1/lam_i - 1/lam_j
    denom = Lj_i ** 2 + Lj ** 2 * h ** 2
    theta = np.mean(Lj * Lj_i / denom, axis=0)
    Htheta = np.mean(Lj * (Lj * h) / denom, axis=0)
    Atheta2 = theta ** 2 + Htheta ** 2
    if p <= n:
        delta = 1.0 / ((1 - c) ** 2 * invlam + 2 * c * (1 - c) * invlam * theta + c ** 2 * invlam * Atheta2)
    else:
        delta0 = 1.0 / ((c - 1) * np.mean(invlam))
        delta = np.concatenate([np.full(p - n, delta0), 1.0 / (invlam * Atheta2)])
    delta = delta * (lam.sum() / delta.sum())   # preserve trace
    sigma = (u * delta) @ u.T
    return (sigma, delta) if return_eigs else sigma


def cov_to_corr(S):
    d = np.sqrt(np.diag(S))
    R = S / np.outer(d, d)
    return (R + R.T) / 2.0
