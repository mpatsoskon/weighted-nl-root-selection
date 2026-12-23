"""DCC-NL: Engle, Ledoit & Wolf (2019, JBES) "Large dynamic covariance matrices".

Steps
  1. Univariate GARCH(1,1) per asset -> conditional variances h_{i,t}, forecast h_{i,T+1}
  2. Devolatilized residuals s_t = r_t / sqrt(h_t)
  3. Correlation targeting matrix C = nonlinear-shrinkage estimate of Cov(s), rescaled to a correlation matrix
  4. Scalar DCC(1,1):  Q_t = (1-a-b) C + a s_{t-1} s_{t-1}' + b Q_{t-1},  R_t = diag(Q_t)^-1/2 Q_t diag(Q_t)^-1/2
     (a, b) estimated by composite likelihood over contiguous pairs (Pakel, Shephard, Sheppard & Engle 2021),
     which is what makes DCC feasible for N in the hundreds/thousands.
  5. One-step-ahead forecast Sigma_{T+1} = D_{T+1} R_{T+1} D_{T+1}

The Matlab reference (DCC_NL06/DCCcov.m) uses the full likelihood via a mex file and
QuEST for step 3; here step 3 uses analytical NL or QIS (Ledoit & Wolf's current recommendation).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import minimize

from .shrinkage import analytical_nl, qis, cov_to_corr, sample_cov

_SHRINKERS = {"analytical_nl": analytical_nl, "qis": qis, "sample": sample_cov}


# ----------------------------------------------------------------------------- GARCH(1,1)
@njit(cache=True)
def _garch_nll_nb(omega, alpha, beta, r2, backcast):
    T = r2.size
    h = backcast
    nll = 0.5 * (np.log(h) + r2[0] / h)
    for t in range(1, T):
        h = omega + alpha * r2[t - 1] + beta * h
        nll += 0.5 * (np.log(h) + r2[t] / h)
    return nll


def _garch_nll_vec(params, R2, backcast):
    """Vectorised GARCH(1,1) Gaussian negative log-lik for all assets at once (params: 3 x N)."""
    omega, alpha, beta = params
    T, N = R2.shape
    h = np.empty((T, N))
    h[0] = backcast
    for t in range(1, T):
        h[t] = omega + alpha * R2[t - 1] + beta * h[t - 1]
    return 0.5 * (np.log(h) + R2 / h).sum(axis=0), h


def fit_garch11(R, max_iter=200):
    """Fit GARCH(1,1) with zero mean to every column of R (T x N) by vectorised projected Newton-free search.

    Uses variance targeting-free QML with a per-asset L-BFGS-B solve, but evaluates all
    assets' likelihoods jointly to keep the Python loop over time only.
    Returns params (N x 3: omega, alpha, beta), conditional variances H (T x N), forecast h_{T+1} (N,).
    """
    R = np.asarray(R, float)
    T, N = R.shape
    R2 = R ** 2
    var = R2.mean(axis=0)
    # backcast as in MFE toolbox: exponentially weighted early-sample variance
    w = 0.94 ** np.arange(int(np.sqrt(T)) + 1)
    w = w / w.sum()
    backcast = (w[:, None] * R2[: w.size]).sum(axis=0)

    # reparametrise: omega = var*(1-alpha-beta) proxy scale; optimise jointly over 2N+N params
    # simple and robust: optimise each asset with L-BFGS-B on (log omega, alpha, beta)
    params = np.empty((N, 3))
    for i in range(N):
        r2 = R2[:, i]
        bc = backcast[i]
        v = var[i]

        def f(x):
            om, al, be = np.exp(x[0]) * v, x[1], x[2]
            if al + be >= 0.99999:
                return 1e10
            return _garch_nll_nb(om, al, be, r2, bc)

        best = None
        for a0, b0 in [(0.05, 0.90), (0.10, 0.85), (0.03, 0.95)]:
            x0 = np.array([np.log(1 - a0 - b0), a0, b0])
            res = minimize(f, x0, method="L-BFGS-B",
                           bounds=[(-20, 2), (1e-6, 0.5), (0.0, 0.9999)],
                           options={"maxiter": max_iter})
            if best is None or res.fun < best.fun:
                best = res
        params[i] = [np.exp(best.x[0]) * v, best.x[1], best.x[2]]
    _, H = _garch_nll_vec(params.T, R2, backcast)
    h_next = params[:, 0] + params[:, 1] * R2[-1] + params[:, 2] * H[-1]
    return params, H, h_next


def fit_garch11_arch(R):
    """Alternative using the `arch` package (slower, used for cross-checking)."""
    from arch import arch_model
    R = np.asarray(R, float)
    T, N = R.shape
    params = np.empty((N, 3))
    H = np.empty((T, N))
    h_next = np.empty(N)
    for i in range(N):
        scale = 100.0
        am = arch_model(R[:, i] * scale, mean="Zero", vol="GARCH", p=1, q=1, rescale=False)
        res = am.fit(disp="off")
        om, al, be = res.params[["omega", "alpha[1]", "beta[1]"]]
        params[i] = [om / scale ** 2, al, be]
        H[:, i] = res.conditional_volatility ** 2 / scale ** 2
        h_next[i] = res.forecast(horizon=1, reindex=False).variance.values[-1, 0] / scale ** 2
    return params, H, h_next


# ----------------------------------------------------------------------------- DCC
@njit(cache=True)
def _composite_nll_nb(a, b, S, C):
    """Negative composite log-likelihood over contiguous pairs (i, i+1), scalar DCC with target C."""
    T, N = S.shape
    k = 1.0 - a - b
    total = 0.0
    for i in range(N - 1):
        j = i + 1
        cii, cjj, cij = C[i, i], C[j, j], C[i, j]
        qii, qjj, qij = cii, cjj, cij
        for t in range(T):
            if t > 0:
                si, sj = S[t - 1, i], S[t - 1, j]
                qii = k * cii + a * si * si + b * qii
                qjj = k * cjj + a * sj * sj + b * qjj
                qij = k * cij + a * si * sj + b * qij
            rho = qij / np.sqrt(qii * qjj)
            om = 1.0 - rho * rho
            x, y = S[t, i], S[t, j]
            total += 0.5 * (np.log(om) + (x * x + y * y - 2.0 * rho * x * y) / om)
    return total / (N - 1)


def _pairs_composite_nll(ab, S, C):
    a, b = ab
    if a < 0 or b < 0 or a + b >= 0.9999:
        return 1e10
    return _composite_nll_nb(a, b, S, C)


def fit_dcc_composite(S, C):
    S = np.ascontiguousarray(S)
    best = None
    for a0, b0 in [(0.01, 0.98), (0.03, 0.95), (0.05, 0.90), (0.10, 0.85)]:
        res = minimize(_pairs_composite_nll, np.array([a0, b0]), args=(S, C),
                       method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 500})
        if best is None or res.fun < best.fun:
            best = res
    return best.x


def dcc_forecast_Q(S, C, a, b):
    """Q_{T+1} in closed form: weighted sum of outer products (no N x N x T array)."""
    T = S.shape[0]
    k = 1.0 - a - b
    # Q_1 = C ; Q_{t+1} = k C + a s_t s_t' + b Q_t  =>  Q_{T+1} = k C sum_{j<T} b^j + a sum_j b^j s_{T-j}s_{T-j}' + b^T C
    wts = a * b ** np.arange(T)[::-1]             # weight on s_t, t=0..T-1 (last obs gets a)
    Q = (k * (1 - b ** T) / (1 - b) + b ** T) * C + (S * wts[:, None]).T @ S
    return Q


@dataclass
class DCCNLResult:
    sigma: np.ndarray          # forecast covariance for T+1
    R: np.ndarray              # forecast correlation for T+1
    C: np.ndarray              # correlation target
    a: float
    b: float
    garch: np.ndarray          # N x 3
    sigma_h: np.ndarray | None = None   # average of the forecasts for T+1..T+horizon (if horizon > 1)


def dcc_average_forecast(C, Q, a, b, garch, h_next, horizon):
    """Average of the covariance forecasts for T+1, ..., T+horizon, as in Engle, Ledoit and Wolf (2019,
    Section 4.3 of their backtest): multi-step GARCH forecasts h_{T+k} = hbar + (alpha+beta)^(k-1)
    (h_{T+1} - hbar) and the usual approximation E[Q_{T+k}] = C + (a+b)^(k-1) (Q_{T+1} - C)."""
    om, al, be = garch.T
    pers = np.minimum(al + be, 0.99999)
    hbar = om / (1.0 - pers)
    out = np.zeros_like(C)
    for k in range(horizon):
        hk = hbar + pers ** k * (h_next - hbar)
        Rk = cov_to_corr(C + (a + b) ** k * (Q - C))
        dk = np.sqrt(hk)
        out += Rk * np.outer(dk, dk)
    return out / horizon


def dcc_nl(X, shrinker="analytical_nl", demean=True, garch="fast", horizon=1):
    """Fit DCC-NL on returns X (T x N) and return the one-step-ahead covariance forecast (.sigma) and,
    if horizon > 1, the average forecast over the next `horizon` days (.sigma_h)."""
    X = np.asarray(X, float)
    if demean:
        X = X - X.mean(axis=0)
    gp, H, h_next = (fit_garch11 if garch == "fast" else fit_garch11_arch)(X)
    S = X / np.sqrt(H)
    C = cov_to_corr(_SHRINKERS[shrinker](S, k=0))
    a, b = fit_dcc_composite(S, C)
    Q = dcc_forecast_Q(S, C, a, b)
    R = cov_to_corr(Q)
    d = np.sqrt(h_next)
    sigma = R * np.outer(d, d)
    sigma_h = dcc_average_forecast(C, Q, a, b, gp, h_next, horizon) if horizon > 1 else None
    return DCCNLResult(sigma=sigma, R=R, C=C, a=float(a), b=float(b), garch=gp, sigma_h=sigma_h)
