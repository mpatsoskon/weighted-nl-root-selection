"""Similarity-weighted nonlinear shrinkage (SW-NL).

Weights over the estimation window
    w_k  propto  K(||s_k - s_T|| / h) * decay^(T-k),     k = 1..T
where s_k is a vector of (lagged, observable) state variables, standardised within the window.

Estimators
  * weighted_cov            weighted sample covariance  S_w = sum_k w_k x_k x_k'   (sum w = 1)
  * swnl_kish               analytical NL (LW 2020) applied to S_w with n replaced by Kish n_eff = 1/sum w^2
  * analytical_nl_weighted  analytical NL for *weighted* sample covariances (WA-NL, derived below)
  * dcc_family              DCC-NL and DCC-SW-NL sharing one GARCH fit; DCC-SW-NL uses a
                            similarity-weighted correlation target.

WA-NL derivation (generalised Marchenko-Pastur, S_w = (1/n) sum d_k x_k x_k', d_k = n w_k):
  m(z) = (1/p) tr (S_w - z)^-1,  e(z) = (1/p) tr Sigma (S_w - z)^-1.
  With X(z) = sum_k w_k / (1 + p w_k e(z)) one has m = int dH(t)/(t X - z), e = int t dH(t)/(t X - z),
  hence z m = X e - 1, i.e. e = (1 + z m) / X, and X solves the scalar equation
        sum_k  w_k / (X + p w_k (1 + z m)) = 1.
  The oracle shrinkage u_i' Sigma u_i -> Im e(lambda_i) / Im m(lambda_i). m(lambda + i0) is estimated
  from the sample spectrum exactly as in Ledoit & Wolf (2020) (Epanechnikov kernel + Hilbert transform),
  with bandwidth n_eff^(-1/3). With equal weights X = 1 - c(1 + lambda m) and the formula reduces
  to Ledoit-Wolf's  lambda / |1 - c - c lambda m|^2  (checked in tests/validate_weighted_nl.py).
  No estimate of the population spectrum is needed (unlike WeSpeR, Oriol 2024).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

_STEP1 = Path(__file__).resolve().parents[2] / "01_novelty_data_replication" / "code"
if str(_STEP1) not in sys.path:
    sys.path.insert(0, str(_STEP1))
from covest.shrinkage import _analytical_nl_from_eigs, _eig_sorted, analytical_nl, cov_to_corr  # noqa: E402
from covest.dcc_nl import dcc_forecast_Q, fit_dcc_composite, fit_garch11  # noqa: E402


# ----------------------------------------------------------------------------- weights
def kish_neff(w) -> float:
    w = np.asarray(w, float)
    w = w / w.sum()
    return float(1.0 / np.sum(w ** 2))


def ewma_weights(n: int, half_life: float | None = None, decay: float | None = None) -> np.ndarray:
    if decay is None:
        decay = 0.5 ** (1.0 / half_life)
    w = decay ** np.arange(n)[::-1]
    return w / w.sum()


def half_life_for_neff(n: int, rho: float) -> float:
    """EWMA half-life giving n_eff = rho * n (used to compare EWMA and SW at equal n_eff)."""
    f = lambda lh: kish_neff(ewma_weights(n, np.exp(lh))) - rho * n
    return float(np.exp(brentq(f, np.log(1.0), np.log(1e6), xtol=1e-6)))


def similarity_weights(states, current, h, decay=1.0, kernel="gaussian", floor=0.0):
    """states: (n,) or (n, q) state variables observed at each date of the window (known at that date);
    current: state at the forecast origin. Distances are Euclidean on within-window standardised states.
    floor in [0,1) mixes in uniform weights (robustness)."""
    S = np.asarray(states, float)
    if S.ndim == 1:
        S = S[:, None]
    n = S.shape[0]
    sd = S.std(axis=0)
    sd[sd == 0] = 1.0
    u2 = ((((S - np.asarray(current, float)) / sd) / h) ** 2).sum(axis=1)
    age = np.arange(n)[::-1]
    if kernel == "gaussian":
        logk = -0.5 * u2 + age * np.log(decay)
        k = np.exp(logk - logk.max())
    elif kernel == "epanechnikov":
        k = np.maximum(1.0 - u2, 0.0) * decay ** age
        if k.sum() == 0:
            k = np.ones(n)
    else:
        raise ValueError(kernel)
    w = k / k.sum()
    if floor > 0:
        w = (1 - floor) * w + floor / n
    return w


def bandwidth_for_neff(states, current, rho, decay=1.0, kernel="gaussian", floor=0.0) -> float:
    """Bandwidth h such that Kish n_eff of the similarity weights equals rho * n."""
    n = len(states)
    f = lambda lh: kish_neff(similarity_weights(states, current, np.exp(lh), decay, kernel, floor)) - rho * n
    lo, hi = np.log(1e-3), np.log(1e3)
    if f(hi) <= 0:
        return float(np.exp(hi))
    if f(lo) >= 0:
        return float(np.exp(lo))
    return float(np.exp(brentq(f, lo, hi, xtol=1e-4)))


def sw_weights_neff(states, current, rho, **kw) -> np.ndarray:
    h = bandwidth_for_neff(states, current, rho, **kw)
    return similarity_weights(states, current, h, **kw)


def swd_weights_neff(states, current, rho, kernel="gaussian") -> np.ndarray:
    """Similarity x recency (the full SW-NL weight K(.) * decay^age). One-parameter family: the
    reduction of n_eff is split equally between time and state, i.e. the decay alone gives
    n_eff = sqrt(rho) * n and the kernel bandwidth is then set so that the product reaches rho * n."""
    n = len(states)
    decay = 0.5 ** (1.0 / half_life_for_neff(n, np.sqrt(rho)))
    h = bandwidth_for_neff(states, current, rho, decay=decay, kernel=kernel)
    return similarity_weights(states, current, h, decay=decay, kernel=kernel)


# ----------------------------------------------------------------------------- estimators
def weighted_cov(X, w, demean=True):
    X = np.asarray(X, float)
    w = np.asarray(w, float)
    w = w / w.sum()
    if demean:
        X = X - w @ X
    return (X * w[:, None]).T @ X


def _density_hilbert(lam, h, x=None):
    """Ledoit-Wolf (2020) kernel estimates of the sample spectral density f and its Hilbert transform Hf,
    at the sample eigenvalues (default) or at arbitrary points x."""
    m = lam.size
    xs = lam if x is None else np.asarray(x, float)
    L = np.repeat(xs[:, None], m, axis=1)
    H = np.repeat((h * lam)[None, :], xs.size, axis=0)
    x = (L - lam[None, :]) / H
    f = (3.0 / 4.0 / np.sqrt(5.0)) * np.mean(np.maximum(1 - x ** 2 / 5.0, 0) / H, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        Ht = (-3.0 / 10.0 / np.pi) * x + (3.0 / 4.0 / np.sqrt(5.0) / np.pi) * (1 - x ** 2 / 5.0) \
            * np.log(np.abs((np.sqrt(5.0) - x) / (np.sqrt(5.0) + x)))
    edge = np.abs(x) == np.sqrt(5.0)
    Ht[edge] = (-3.0 / 10.0 / np.pi) * x[edge]
    # For large |x| the two terms above cancel to ~ -1/(pi x) and the closed form loses all precision
    # (absolute error ~ x^2 eps). Use the moment expansion of the Epanechnikov kernel on [-sqrt5, sqrt5],
    # H(x) = -(1/(pi x)) (1 + mu2/x^2 + mu4/x^4 + mu6/x^6 + ...), mu_2k = 3 * 5^k / ((2k+1)(2k+3)).
    far = np.abs(x) > 30.0
    if far.any():
        xi = 1.0 / x[far]
        x2 = xi * xi
        Ht[far] = -(xi / np.pi) * (1.0 + x2 * (1.0 + x2 * (15.0 / 7.0 + x2 * (125.0 / 21.0 + x2 * (625.0 / 33.0)))))
    Hf = np.mean(Ht / H, axis=1)
    return f, Hf


def kernel_a(lam, h, x=None):
    """a(x) = 1 + x m(x + i0) with the kernel estimate of m, at the eigenvalues or at points x."""
    f, Hf = _density_hilbert(lam, h, x)
    xs = lam if x is None else np.asarray(x, float)
    return 1.0 + xs * np.pi * (Hf + 1j * f)


def _kernel_a_scalar(x, lam, hl):
    """kernel_a at a single point x (hl = h * lam); same formulas as _density_hilbert, less overhead."""
    u = (x - lam) / hl
    f = (3.0 / 4.0 / np.sqrt(5.0)) * np.mean(np.maximum(1.0 - u * u / 5.0, 0.0) / hl)
    far = np.abs(u) > 30.0
    un = np.where(far, 1.0, u)
    with np.errstate(divide="ignore", invalid="ignore"):
        Ht = (-3.0 / 10.0 / np.pi) * un + (3.0 / 4.0 / np.sqrt(5.0) / np.pi) * (1.0 - un * un / 5.0) \
            * np.log(np.abs((np.sqrt(5.0) - un) / (np.sqrt(5.0) + un)))
    edge = np.abs(un) == np.sqrt(5.0)
    Ht[edge] = (-3.0 / 10.0 / np.pi) * un[edge]
    if far.any():
        xi = 1.0 / u[far]
        x2 = xi * xi
        Ht[far] = -(xi / np.pi) * (1.0 + x2 * (1.0 + x2 * (15.0 / 7.0 + x2 * (125.0 / 21.0 + x2 * (625.0 / 33.0)))))
    return 1.0 + x * np.pi * (np.mean(Ht / hl) + 1j * f)


def lead_points(lam, h, n_lead=32):
    """Points to the right of the spectrum, from just outside the support of the kernel density estimate
    (where a is real and negative) down to just above the largest eigenvalue."""
    t = np.r_[1.001, np.linspace(1.0, 0.0, n_lead + 1)[1:-1]]
    return lam[-1] * (1.0 + np.sqrt(5.0) * h * t)


def outer_root(w, p, a_real):
    """For real a < 0 the equation sum_k w_k e / (1 + p w_k e) = a has exactly one root e in
    (-1/(p w_max), 0) (Proposition 4 of the paper); all other roots lie between the poles -1/(p w_k).
    Returns X = a / e."""
    pw = p * w
    lo = -1.0 / pw.max()
    F = lambda e: float((w * e / (1.0 + pw * e)).sum()) - a_real
    lo_in = lo * (1.0 - 1e-12)
    while F(lo_in) > 0:                    # move closer to the pole until the sign changes
        lo_in = lo + (lo_in - lo) * 1e-3
        if lo_in == lo:
            raise ValueError("outer root not bracketed")
    e = brentq(F, lo_in, 0.0, xtol=1e-300, rtol=8.9e-16, maxiter=500)
    return a_real / e


def _solve_X(w, p, a, tol=1e-12, maxit=100):
    """Solve sum_k w_k / (X + p w_k a) = 1 for complex X, one equation per entry of a (Newton,
    started at the Kish approximation X0 = 1 - p sum(w^2) a, with step halving)."""
    pw = p * w
    X = 1.0 - p * np.sum(w ** 2) * a

    def g(Xv):
        inv = 1.0 / (Xv[:, None] + pw[None, :] * a[:, None])
        return (w[None, :] * inv).sum(axis=1) - 1.0, -(w[None, :] * inv ** 2).sum(axis=1)

    G, Gp = g(X)
    for _ in range(maxit):
        step = G / Gp
        t = 1.0
        for _ in range(30):
            Xn = X - t * step
            Gn, Gpn = g(Xn)
            if np.all(np.abs(Gn) <= np.abs(G) + 1e-15):
                break
            t /= 2
        X, G, Gp = Xn, Gn, Gpn
        if np.max(np.abs(G)) < tol:
            break
    return X, float(np.max(np.abs(G)))


def _newton_steps(X, a, w, p, iters=8):
    pw = p * w
    for _ in range(iters):
        inv = 1.0 / (X[:, None] + pw[None, :] * a[:, None])
        G = (w[None, :] * inv).sum(axis=1) - 1.0
        Gp = -(w[None, :] * inv ** 2).sum(axis=1)
        step = G / Gp
        t = np.ones_like(X.real)
        for _ in range(20):                      # per-entry step halving
            Xn = X - t * step
            Gn = (w[None, :] / (Xn[:, None] + pw[None, :] * a[:, None])).sum(axis=1) - 1.0
            worse = np.abs(Gn) > np.abs(G) + 1e-15
            if not worse.any():
                break
            t = np.where(worse, t / 2, t)
        X = Xn
    return X


def _solve_X_homotopy(w, p, lam, m_kernel, h, n_eta=40, n_blend=10):
    """Root selection by continuation. For z = lam + i*eta with eta large the equation has a single
    admissible root close to X = 1; we follow it as eta decreases to h*lam, using the exact empirical
    Stieltjes transform m_emp(z) = mean(1/(lam_j - z)), and then blend m_emp(lam + i h lam) into the
    kernel estimate m_kernel(lam + i0)."""
    X = np.ones(lam.size, complex)
    for r in np.geomspace(1e4, 1.0, n_eta):
        z = lam + 1j * r * h * lam
        m = np.mean(1.0 / (lam[None, :] - z[:, None]), axis=1)
        X = _newton_steps(X, 1.0 + z * m, w, p)
    m0 = m
    for t in np.linspace(0, 1, n_blend + 1)[1:]:
        mt = (1 - t) * m0 + t * m_kernel
        X = _newton_steps(X, 1.0 + lam * mt, w, p)
    X = _newton_steps(X, 1.0 + lam * m_kernel, w, p, iters=30)
    a = 1.0 + lam * m_kernel
    resid = np.abs((w[None, :] / (X[:, None] + p * w[None, :] * a[:, None])).sum(axis=1) - 1.0)
    return X, float(resid.max())


def _solve_X_sweep(w, p, a, a_lead=None, max_rel_step=0.05, stats=None, afun=None, x=None, x_lead=None,
                   max_root_step=0.02):
    """Root selection by continuation along the spectrum (a ordered by increasing eigenvalue).

    The correct root X(z) = k(z) is analytic in z. To the right of the spectrum a(z) is real and negative
    and the correct root is the unique root with e = a/X in (-1/(p w_max), 0) (outer_root, Proposition 4).
    If a_lead is given (values of a from a real negative one down to just above the largest eigenvalue),
    the iteration starts at that root, found by bracketing, and follows it through a_lead and then down
    the spectrum: each equation is solved by Newton started at a first-order (tangent) prediction from
    the root of the previous point. If a_lead is None the start is the Kish-anchored Newton iteration at
    the largest eigenvalue (the rule of the December 12 version of the paper).

    Step control. If afun (a callable x -> a(x)) and the abscissae x (and x_lead) are given, a segment
    is bisected in x whenever the root moves by more than max_root_step (relative) over it (and, if
    max_rel_step is not None, whenever a moves by more than max_rel_step): the root is followed along
    the curve a(x) itself, in steps that are small compared with the distance to neighbouring roots. Without afun, a segment on which a changes by more
    than max_rel_step is followed along the chord in substeps (December 12 behaviour).
    stats (dict) receives the number of restarts (n_restart), the number of path points (n_path), the
    number of accepted jumps (n_jump: points accepted because the bisection limit was reached although
    Newton had converged to a root further than max_root_step from the previous one, i.e. a possible
    change of branch), the largest accepted relative root move (max_jump) and the index, in increasing
    eigenvalue order, of the eigenvalue interval of the first jump met going down the spectrum
    (first_jump; -1 if none or if it occurred in the lead)."""
    pw = p * w
    kish_c = p * np.sum(w ** 2)

    wpw = w * pw

    def newton(x_, ai):
        """Damped Newton for sum_k w_k / (X + p w_k a) = 1; returns (root, residual, 1 / (X + p w a))."""
        inv = 1.0 / (x_ + pw * ai)
        G = w @ inv - 1.0
        for _ in range(100):
            if abs(G) < 1e-12:
                break
            step, t = -G / (w @ (inv * inv)), 1.0
            for _ in range(30):
                xn = x_ - t * step
                invn = 1.0 / (xn + pw * ai)
                Gn = w @ invn - 1.0
                if abs(Gn) <= abs(G) + 1e-15:
                    break
                t /= 2
            x_, G, inv = xn, Gn, invn
        return x_, abs(G), inv

    def tangent(inv):                    # dX/da along the root branch, from 1 / (X + p w a) at the root
        q = inv * inv
        return -(wpw @ q) / (w @ q)

    a = np.asarray(a, complex)
    lead = a_lead is not None and np.real(a_lead[0]) < 0
    if lead:
        a_lead = np.array(a_lead, complex)
        a_lead[0] = a_lead[0].real
        path = np.r_[a_lead, a[::-1]]
    else:
        path = a[::-1].copy()
    n_lead = path.size - a.size
    X = np.empty(path.size, complex)
    R = np.zeros(path.size)
    X[0] = complex(outer_root(w, p, path[0].real)) if lead else _solve_X(w, p, path[:1])[0][0]
    n_restart, n_pts, n_jump, max_jump, first_jump = 0, 1, 0, 0.0, -1
    if afun is not None:
        xs = np.r_[x_lead, np.asarray(x, float)[::-1]] if lead else np.asarray(x, float)[::-1]
        xc, ac, Xc = xs[0], path[0], X[0]
        invc = 1.0 / (Xc + pw * ac)
        for i in range(1, path.size):
            stack = [(xs[i], path[i])]
            while stack:
                xt, at = stack[-1]
                xp = Xc + tangent(invc) * (at - ac)
                xn, r, invn = newton(xp if np.isfinite(xp) else Xc, at)
                conv = np.isfinite(xn) and r < 1e-8
                small = conv and abs(xn - Xc) <= max_root_step * min(abs(Xc), abs(xn)) \
                    and (max_rel_step is None or abs(at - ac) <= max_rel_step * max(min(abs(ac), abs(at)), 1e-3))
                if small or abs(xt - xc) <= 1e-10 * abs(xc) or len(stack) > 48:
                    if not conv:         # give up on this point: restart from the Kish approximation
                        xn, r, invn = newton(1.0 - kish_c * at, at)
                        n_restart += 1
                    elif not small:      # converged, but the root moved by more than max_root_step
                        n_jump += 1
                        max_jump = max(max_jump, abs(xn - Xc) / min(abs(Xc), abs(xn)))
                        if first_jump < 0 and i >= n_lead:
                            first_jump = path.size - 1 - i
                    xc, ac, Xc, invc = xt, at, xn, invn
                    stack.pop()
                    n_pts += 1
                else:
                    xm = 0.5 * (xc + xt)
                    stack.append((xm, complex(afun(xm))))
            X[i], R[i] = Xc, r
    else:
        for i in range(1, path.size):
            a0, a1 = path[i - 1], path[i]
            nsub = int(min(64, max(1, np.ceil(abs(a1 - a0) / (max_rel_step * abs(a0))))))
            while True:
                x_, ok = X[i - 1], True
                for t in np.arange(1, nsub + 1) / nsub:
                    x_, r, _ = newton(x_, a0 + t * (a1 - a0))
                    if not (np.isfinite(x_) and r < 1e-8):
                        ok = False
                        break
                if ok or nsub >= 1024:
                    break
                nsub *= 2
            if not ok:
                x_, r, _ = newton(1.0 - kish_c * a1, a1)
                n_restart += 1
            X[i], R[i] = x_, r
        n_pts = path.size
    if stats is not None:
        stats.update(n_restart=n_restart, n_path=int(n_pts), n_jump=n_jump, max_jump=float(max_jump), first_jump=first_jump)
    return X[n_lead:][::-1], float(R[n_lead:].max())


def analytical_nl_weighted(X, w, demean=True, return_eigs=False, return_info=False, root="sweep"):
    """WA-NL: analytical nonlinear shrinkage of a weighted sample covariance (requires p < #{w > 0}).
    root = "sweep" (default; the rule of the paper: the root is identified to the right of the spectrum,
                    where it is unique in an explicit interval, and followed down the spectrum),
           "sweep-kish" (continuation started by a Kish-anchored Newton iteration at the largest
                    eigenvalue; the rule of the December 12 version),
           "kish"  (Newton from the Kish approximation at every eigenvalue; reliable only for p <= n_eff
                    with similarity weights; the rule of the results stored in results/v2_kish_rule),
           "sweep-chord" (provable start, chords between eigenvalues, no step control on the root),
           "homotopy" (continuation in Im z; experimental, slow)."""
    X = np.asarray(X, float)
    n, p = X.shape
    w = np.asarray(w, float)
    w = w / w.sum()
    if p >= np.sum(w > 0):
        raise ValueError("WA-NL needs p < number of positively weighted observations")
    S = weighted_cov(X, w, demean)
    lam, u = _eig_sorted(S)
    lam = np.clip(lam, 1e-300, None)
    neff = kish_neff(w)
    h = neff ** (-1.0 / 3.0)
    f, Hf = _density_hilbert(lam, h)
    m = np.pi * (Hf + 1j * f)
    a = 1.0 + lam * m
    stats = {}
    if root == "homotopy":
        Xz, resid = _solve_X_homotopy(w, p, lam, m, h)
    elif root == "sweep":
        xl = lead_points(lam, h)
        hl = h * lam
        Xz, resid = _solve_X_sweep(w, p, a, kernel_a(lam, h, xl), stats=stats, max_rel_step=None,
                                   afun=lambda x_: _kernel_a_scalar(x_, lam, hl), x=lam, x_lead=xl)
    elif root == "sweep-chord":         # provable start, chords between eigenvalues
        Xz, resid = _solve_X_sweep(w, p, a, kernel_a(lam, h, lead_points(lam, h)), stats=stats)
    elif root == "sweep-kish":
        Xz, resid = _solve_X_sweep(w, p, a, stats=stats)
    elif root == "kish":
        Xz, resid = _solve_X(w, p, a)
    else:
        raise ValueError(root)
    with np.errstate(all="ignore"):
        d = (a / Xz).imag / m.imag
    bad = ~np.isfinite(d) | (d <= 0)
    if bad.any():                       # numerical safety: linear interpolation over good neighbours
        good = np.flatnonzero(~bad)
        d[bad] = np.interp(np.flatnonzero(bad), good, d[good]) if good.size else lam[bad]
    sigma = (u * d) @ u.T
    out = [sigma]
    if return_eigs:
        out.append(d)
    if return_info:
        out.append({"neff": neff, "resid": resid, "n_fallback": int(bad.sum()), "lam": lam, "u": u,
                    "n_restart": stats.get("n_restart", 0), "n_path": stats.get("n_path", p), "a": a, "X": Xz,
                    "n_jump": stats.get("n_jump", 0), "max_jump": stats.get("max_jump", 0.0),
                    "first_jump": stats.get("first_jump", -1)})
    return out[0] if len(out) == 1 else tuple(out)


def ewma_nl_closed_form(X, decay, demean=True, return_eigs=False):
    """Analytical NL for exponential weights with the closed form of Oriol (2025, Prop. 5.5.1):
    with weight density delta(t) = beta exp(-alpha t), t in [0,1], beta = alpha / (1 - exp(-alpha)),
        e(lambda) = (exp(alpha c a) - 1) / (c beta (1 - exp(alpha (c a - 1)))),   a = 1 + lambda m,
    and d = Im e / Im m. It is the continuous-weight limit of the WA-NL equation, has a single
    solution (no root selection), and uses the same kernel estimate of m as WA-NL."""
    X = np.asarray(X, float)
    n, p = X.shape
    w = ewma_weights(n, decay=decay)
    lam, u = _eig_sorted(weighted_cov(X, w, demean))
    lam = np.clip(lam, 1e-300, None)
    f, Hf = _density_hilbert(lam, kish_neff(w) ** (-1.0 / 3.0))
    m = np.pi * (Hf + 1j * f)
    a = 1.0 + lam * m
    alpha, c = -n * np.log(decay), p / n
    beta = alpha / (1.0 - np.exp(-alpha))
    e = np.expm1(alpha * c * a) / (c * beta * (-np.expm1(alpha * (c * a - 1.0))))
    d = e.imag / m.imag
    bad = ~np.isfinite(d) | (d <= 0)
    if bad.any():
        good = np.flatnonzero(~bad)
        d[bad] = np.interp(np.flatnonzero(bad), good, d[good]) if good.size else lam[bad]
    sigma = (u * d) @ u.T
    return (sigma, d) if return_eigs else sigma


def swnl_kish(X, w, demean=True, return_eigs=False, extend=False):
    """Kish shortcut: equal-weight analytical NL applied to S_w with n replaced by Kish n_eff.
    extend=False: the usual shortcut, which requires p < n_eff - 1.
    extend=True : the same formula d = lambda / |1 - c - c lambda m|^2 with c = p / n_eff evaluated for
                  any c, including c >= 1 (S_w has full rank as long as p < #{w > 0}, so there are no
                  null eigenvalues and the p > n branch of Ledoit-Wolf does not apply). This is the
                  first-order truncation of Proposition 2 and serves as a baseline for p > n_eff."""
    X = np.asarray(X, float)
    p = X.shape[1]
    neff = kish_neff(w)
    lam, u = _eig_sorted(weighted_cov(X, w, demean))
    if not extend:
        if p >= neff - 1:
            raise ValueError(f"Kish SW-NL needs p < n_eff (p={p}, n_eff={neff:.0f})")
        return _analytical_nl_from_eigs(lam, u, neff, p, return_eigs)
    lam = np.clip(lam, 1e-300, None)
    f, Hf = _density_hilbert(lam, neff ** (-1.0 / 3.0))
    c = p / neff
    d = lam / np.abs(1.0 - c - c * lam * np.pi * (Hf + 1j * f)) ** 2
    sigma = (u * d) @ u.T
    return (sigma, d) if return_eigs else sigma


def weighted_linear_shrinkage(X, w, demean=True):
    """Ledoit-Wolf (2004) linear shrinkage towards a multiple of the identity for a weighted sample
    covariance S_w = sum_k w_k x_k x_k'. The estimation error of S_w is measured by
    b^2 = sum_k w_k^2 ||x_k x_k' - S_w||^2 / p, which reduces to the original formula for w_k = 1/n."""
    X = np.asarray(X, float)
    w = np.asarray(w, float)
    w = w / w.sum()
    if demean:
        X = X - w @ X
    p = X.shape[1]
    S = (X * w[:, None]).T @ X
    mu = np.trace(S) / p
    d2 = np.sum((S - mu * np.eye(p)) ** 2) / p
    q = np.einsum("ij,ij->i", X, X) ** 2 - 2.0 * np.einsum("ij,ij->i", X @ S, X) + np.sum(S ** 2)
    b2 = min(float(np.sum(w ** 2 * q)) / p, d2)
    return (b2 / d2) * mu * np.eye(p) + (1.0 - b2 / d2) * S


def _pava(y):
    """Isotonic (non-decreasing) least-squares fit, pool-adjacent-violators."""
    v, n = [], []
    for yi in y:
        v.append(float(yi)); n.append(1)
        while len(v) > 1 and v[-2] > v[-1]:
            tot = n[-2] + n[-1]
            v[-2] = (v[-2] * n[-2] + v[-1] * n[-1]) / tot
            n[-2] = tot
            v.pop(); n.pop()
    return np.repeat(v, n)


def cv_nl_weighted(X, w, K=5, demean=True, return_eigs=False):
    """Cross-validated eigenvalues for a weighted sample covariance (in the spirit of Bartz 2016 and of
    NERCOME, Lam 2016; no spectral equation, hence no root to select and no restriction on p / n_eff).
    The observations are split into K interleaved folds. For each fold the eigenvectors u_i^(-j) of the
    weighted covariance of the other folds are computed, and
        d_i = sum_k w_k (u_i^(-j(k))' x_k)^2
    is the weighted out-of-fold variance along the i-th eigenvector. The d_i are made monotone by
    isotonic regression and combined with the eigenvectors of the full weighted covariance."""
    X = np.asarray(X, float)
    w = np.asarray(w, float)
    w = w / w.sum()
    if demean:
        X = X - w @ X
    n, p = X.shape
    lam, u = _eig_sorted((X * w[:, None]).T @ X)
    fold = np.arange(n) % K
    d = np.zeros(p)
    for j in range(K):
        te = fold == j
        wt = np.where(te, 0.0, w)
        _, ut = _eig_sorted((X * wt[:, None]).T @ X)
        d += (w[te][:, None] * (X[te] @ ut) ** 2).sum(axis=0)
    d = np.clip(_pava(d), 1e-300, None)
    sigma = (u * d) @ u.T
    return (sigma, d) if return_eigs else sigma


# ----------------------------------------------------------------------------- DCC with SW target
def dcc_family(X, targets: dict, demean=True):
    """Fit GARCH once and return {name: Sigma_{T+1}} for several correlation targets.
    targets: name -> weights (None = equal weights, i.e. the original DCC-NL)."""
    X = np.asarray(X, float)
    if demean:
        X = X - X.mean(axis=0)
    _, H, h_next = fit_garch11(X)
    S = X / np.sqrt(H)
    d = np.sqrt(h_next)
    out = {}
    for name, w in targets.items():
        C = cov_to_corr(analytical_nl(S, k=0) if w is None else analytical_nl_weighted(S, w, demean=False))
        a, b = fit_dcc_composite(S, C)
        R = cov_to_corr(dcc_forecast_Q(S, C, a, b))
        out[name] = R * np.outer(d, d)
    return out


# ----------------------------------------------------------------------------- data-driven choice of rho
def sw_nl_rho(Xwin, s_win, rho, scheme="sw"):
    """Estimator for one window and one rho; rho = 1 means equal weights (plain analytical NL)."""
    Xc = Xwin - Xwin.mean(axis=0)
    n = Xc.shape[0]
    if rho >= 1:
        w = np.full(n, 1.0 / n)
    elif scheme == "sw":
        w = sw_weights_neff(s_win, s_win[-1], rho)
    elif scheme == "swd":
        w = swd_weights_neff(s_win, s_win[-1], rho)
    else:
        w = ewma_weights(n, half_life_for_neff(n, rho))
    return analytical_nl_weighted(Xc, w, demean=False)


def select_rho(X, s, rhos=(1.0, 0.75, 0.5, 0.25, 0.15, 0.1), window=1260, hold=21, n_val=12, scheme="sw",
               max_ratio=1.5):
    """Choose rho by pseudo-out-of-sample GMV variance on the last n_val holding periods before the
    forecast origin (len(X)). Uses only data available at each validation origin.
    Candidates with p > max_ratio * rho * window are dropped (WA-NL reliability, see README).
    Returns (best rho, {rho: realised variance})."""
    X = np.asarray(X, float)
    s = np.asarray(s, float)
    T, p = X.shape
    if T < window + n_val * hold:
        raise ValueError("need window + n_val*hold observations")
    cands = [r for r in rhos if r >= 1 or p <= max_ratio * r * window]
    score = {}
    for r in cands:
        rets = []
        for j in range(n_val, 0, -1):
            t0 = T - j * hold
            S = sw_nl_rho(X[t0 - window:t0], s[t0 - window:t0], r, scheme)
            w = np.linalg.solve(S, np.ones(p))
            w /= w.sum()
            rets.append(X[t0:t0 + hold] @ w)
        score[r] = float(np.var(np.concatenate(rets)))
    return min(score, key=score.get), score
