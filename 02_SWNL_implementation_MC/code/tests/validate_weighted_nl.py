"""Validate WA-NL (analytical NL for weighted sample covariances) against the oracle u_i' Sigma u_i.

Static setting: x_k iid N(0, Sigma), weights fixed and independent of the data (the setting of the theory).
1. Equal weights: WA-NL must coincide with Ledoit-Wolf analytical NL.
2. EWMA and similarity (kernel) weights: distance of estimated shrunk eigenvalues to the oracle, and
   PRIAL relative to the weighted sample covariance, for WA-NL vs the Kish n_eff shortcut.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swnl import (analytical_nl, analytical_nl_weighted, ewma_weights, half_life_for_neff, kish_neff,  # noqa
                  similarity_weights, bandwidth_for_neff, swnl_kish, weighted_cov)


def population(p, rng):
    # Ledoit-Wolf style spectrum: 20% at 1, 40% at 3, 40% at 10, random eigenvectors
    ev = np.r_[np.ones(p // 5), 3 * np.ones(2 * p // 5), 10 * np.ones(p - p // 5 - 2 * p // 5)]
    Q, _ = np.linalg.qr(rng.standard_normal((p, p)))
    return (Q * ev) @ Q.T, Q * np.sqrt(ev)


def ar1_state(n, phi, rng):
    s = np.empty(n)
    s[0] = rng.standard_normal()
    for t in range(1, n):
        s[t] = phi * s[t - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal()
    return s


def frob(A, B):
    return np.linalg.norm(A - B) ** 2


def main():
    rng = np.random.default_rng(20261207)
    n = 1260
    ok = True

    print("== 1. equal weights: WA-NL vs Ledoit-Wolf analytical NL ==")
    for p in (100, 400):
        Sig, half = population(p, rng)
        X = rng.standard_normal((n, p)) @ half.T
        A = analytical_nl(X, k=0)
        B = analytical_nl_weighted(X, np.ones(n), demean=False)
        e = np.linalg.norm(A - B) / np.linalg.norm(A)
        ok &= e < 1e-8
        print(f"  p={p}: rel. Frobenius diff = {e:.1e}")

    print("== 2. weighted: distance to oracle (mean over reps) ==")
    print("  weights            p   n_eff | eig-err WA  eig-err Kish | PRIAL WA  PRIAL Kish   max resid")
    reps = 10
    for p in (100, 250):
        Sig, half = population(p, rng)
        for label, rho in [("EWMA  rho=0.50", 0.5), ("EWMA  rho=0.25", 0.25),
                           ("kernel rho=0.50", 0.5), ("kernel rho=0.25", 0.25), ("kernel rho=0.15", 0.15)]:
            res = {"eWA": [], "eK": [], "pWA": [], "pK": [], "neff": [], "resid": []}
            for r in range(reps):
                if label.startswith("EWMA"):
                    w = ewma_weights(n, half_life_for_neff(n, rho))
                else:
                    s = ar1_state(n, 0.99, rng)
                    w = similarity_weights(s, s[-1], bandwidth_for_neff(s, s[-1], rho))
                X = rng.standard_normal((n, p)) @ half.T
                Sw = weighted_cov(X, w, demean=False)
                sWA, dWA, info = analytical_nl_weighted(X, w, demean=False, return_eigs=True, return_info=True)
                u = info["u"]
                d_or = np.einsum("ij,jk,ki->i", u.T, Sig, u)
                S_or = (u * d_or) @ u.T
                res["eWA"].append(np.linalg.norm(dWA - d_or) / np.linalg.norm(d_or))
                res["resid"].append(info["resid"])
                res["neff"].append(info["neff"])
                base = frob(Sw, Sig) - frob(S_or, Sig)
                res["pWA"].append((frob(Sw, Sig) - frob(sWA, Sig)) / base)
                if p < info["neff"] - 1:
                    sK, dK = swnl_kish(X, w, demean=False, return_eigs=True)
                    res["eK"].append(np.linalg.norm(dK - d_or) / np.linalg.norm(d_or))
                    res["pK"].append((frob(Sw, Sig) - frob(sK, Sig)) / base)
            mk = lambda k: f"{np.mean(res[k]):9.3f}" if res[k] else "      n/a"
            se = lambda k: f"{np.std(res[k], ddof=1) / np.sqrt(len(res[k])):.4f}" if res[k] else "n/a"
            print(f"  {label:16s} {p:4d} {np.mean(res['neff']):6.0f} |{mk('eWA')}  {mk('eK')}    |"
                  f"{mk('pWA')}  {mk('pK')}   {max(res['resid']):.1e}"
                  f"   se: eWA {se('eWA')} eK {se('eK')} pWA {se('pWA')} pK {se('pK')}")
            ok &= np.mean(res["eWA"]) <= np.mean(res["eK"]) + 0.01 if res["eK"] else True
    print("ALL OK" if ok else "CHECK FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
