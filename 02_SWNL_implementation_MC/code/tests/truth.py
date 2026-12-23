"""Exact solution of the coupled system (A1) for a known population spectrum and given weights.

    k(z) = sum_k w_k / (1 + p w_k e(z)),      e(z) = (1/p) sum_j tau_j / (k(z) tau_j - z)

true_system(x, w, tau) returns k, e, m and a = 1 + z m at z = x (1 + i eta_rel), the unique solution with
Im e > 0, by Newton in e with continuation in Im z from 1e3 x down to eta_rel x. Faster replacement of
root_truth.true_k (relative tolerance, converged entries are frozen); the two agree to 1e-9
(check: python truth.py).
"""
import numpy as np


def true_system(x, w, tau, hs=None, eta_rel=1e-4, n_eta=80, tol=1e-12, maxit=60):
    x = np.asarray(x, float)
    tau = np.asarray(tau, float)
    hs = np.full(tau.size, 1.0 / tau.size) if hs is None else np.asarray(hs, float)
    p = None

    def make(pw, w):
        def F(e, z):
            den = 1.0 + pw[None, :] * e[:, None]
            k = (w[None, :] / den).sum(axis=1)
            dk = -(w[None, :] * pw[None, :] / den ** 2).sum(axis=1)
            q = k[:, None] * tau[None, :] - z[:, None]
            f = e - (hs * tau / q).sum(axis=1)
            df = 1.0 + dk * (hs * tau ** 2 / q ** 2).sum(axis=1)
            return f, df, k
        return F

    def solve(p_):
        pw = p_ * w
        F = make(pw, w)
        e = None
        for r in np.geomspace(1e3, eta_rel, n_eta):
            z = x * (1 + 1j * r)
            if e is None:
                e = -(tau @ hs) / z
            act = np.ones(x.size, bool)
            for _ in range(maxit):
                idx = np.flatnonzero(act)
                if idx.size == 0:
                    break
                f, df, _ = F(e[idx], z[idx])
                done = np.abs(f) <= tol * np.maximum(1.0, np.abs(e[idx]))
                act[idx[done]] = False
                idx, f, df = idx[~done], f[~done], df[~done]
                if idx.size == 0:
                    break
                step = f / df
                t = np.ones(idx.size)
                en = e[idx] - step
                for _ in range(40):                # stay in C+ and do not increase the residual
                    fn = F(en, z[idx])[0]
                    bad = (en.imag <= 0) | ~(np.abs(fn) <= np.abs(f) * (1 + 1e-12) + 1e-300)
                    if not bad.any():
                        break
                    t = np.where(bad, t / 2, t)
                    en = e[idx] - t * step
                e[idx] = np.where(bad, e[idx], en)
        f, _, k = F(e, z)
        m = (hs / (k[:, None] * tau[None, :] - z[:, None])).sum(axis=1)
        return k, e, m, z, np.abs(f) / np.maximum(1.0, np.abs(e))

    return solve


def true_k2(x, w, p, tau, hs=None, **kw):
    k, e, m, z, res = true_system(x, w, tau, hs, **kw)(p)
    return k, e, m, 1.0 + z * m, res


if __name__ == "__main__":
    import sys, time
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from swnl import sw_weights_neff, weighted_cov, _eig_sorted
    from root_truth import true_k, hshares, TAU
    from validate_weighted_nl import ar1_state, population
    n, rho = 630, 0.25
    for ratio in (0.8, 1.5):
        rng = np.random.default_rng(1)
        p = int(round(ratio * rho * n))
        Sig, half = population(p, rng)
        s = ar1_state(n, 0.99, rng); w = sw_weights_neff(s, s[-1], rho)
        lam, _ = _eig_sorted(weighted_cov(rng.standard_normal((n, p)) @ half.T, w, False))
        t0 = time.time(); k0 = true_k(lam, w, p)[0]; t1 = time.time()
        k1, e1, m1, a1, res = true_k2(lam, w, p, TAU, hshares(p)); t2 = time.time()
        print(f"ratio {ratio}: old {t1-t0:.1f}s new {t2-t1:.1f}s  max rel diff {np.max(np.abs(k1-k0)/np.abs(k0)):.1e}  resid {res.max():.1e}")
