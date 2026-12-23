"""Sensitivity to demeaning (independent referee, 22/12/2026, major comment 3).

The simulations of the note use mean-zero data and the uncentred S_w = X' W X. With the equal-weight mean removed,
S_c = X' M W M X, M = I - 11'/n. For Gaussian data X = Z Sigma^{1/2} and Z' (M W M) Z has the law of
Z' diag(v) Z, v = eigenvalues of M W M, so the exact reference for S_c is the system with weights v instead of w.
Per replication of the baseline (n = 1260, rho = 0.25, three-point spectrum, state-kernel weights):
  * WA-NL and CV on the uncentred and on the demeaned sample: smallest ratio d_hat / d_oracle (failure if < 0.1),
    GMV loss;
  * on the demeaned sample, the exact shrinkage d(x) = Im e / Im m at its eigenvalues with weights w (centring
    ignored) and with weights v: relative difference, overall and at the smallest eigenvalue (first EX reps).
Usage: python demean_check.py [reps=100] [exact=20] [ratios=1,1.5,1.9,2.5] [procs=4]
Output: results/demean_check.csv
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

MC = Path(__file__).resolve().parents[2] / "02_SWNL_implementation_MC" / "code"
sys.path.insert(0, str(MC)); sys.path.insert(0, str(MC / "tests"))
from swnl import _eig_sorted, analytical_nl_weighted, cv_nl_weighted, sw_weights_neff, weighted_cov  # noqa: E402
from root_grid import spectrum  # noqa: E402
from truth import true_k2  # noqa: E402
from validate_weighted_nl import ar1_state  # noqa: E402

O = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
REPS, EX, PROCS = int(O.get("reps", 100)), int(O.get("exact", 20)), int(O.get("procs", 4))
RATIOS = [float(x) for x in O.get("ratios", "1,1.5,1.9,2.5").split(",")]
N, RHO = 1260, 0.25


def one(job):
    ratio, rep = job
    rng = np.random.default_rng([41, N, int(ratio * 100), rep])
    p = int(round(ratio * RHO * N))
    tau = spectrum("3pt", p)
    Q, _ = np.linalg.qr(rng.standard_normal((p, p)))
    Sig = (Q * tau) @ Q.T
    s = ar1_state(N, 0.99, rng)
    w = sw_weights_neff(s, s[-1], RHO); w = w / w.sum()
    X = rng.standard_normal((N, p)) @ (Q * np.sqrt(tau)).T
    g0 = 1.0 / np.linalg.solve(Sig, np.ones(p)).sum()
    row = dict(ratio=ratio, rep=rep, p=p)
    for lab, Y in (("unc", X), ("dem", X - X.mean(axis=0))):
        lam, u = _eig_sorted(weighted_cov(Y, w, False))
        dor = np.einsum("ij,jk,ki->i", u.T, Sig, u)
        with np.errstate(all="ignore"):
            S_wa, d_wa = analytical_nl_weighted(Y, w, False, True)
            S_cv, d_cv = cv_nl_weighted(Y, w, K=5, demean=False, return_eigs=True)
        for k, S, d in (("WA", S_wa, d_wa), ("CV", S_cv, d_cv)):
            x = np.linalg.solve(S, np.ones(p)); x /= x.sum()
            row[f"minr_{k}_{lab}"] = float(np.min(d / dor))
            row[f"gmv_{k}_{lab}"] = float(x @ Sig @ x / g0)
        if lab == "dem" and rep < EX:
            Mw = (np.eye(N) - 1.0 / N) * w[None, :]                # M W
            Mw = Mw @ (np.eye(N) - 1.0 / N)                         # M W M
            v = np.clip(np.linalg.eigvalsh(Mw), 0.0, None)
            lamc = np.clip(lam, 1e-300, None)
            with np.errstate(all="ignore"):
                _, e1, m1, _, r1 = true_k2(lamc, w, p, tau)
                _, e2, m2, _, r2 = true_k2(lamc, v, p, tau)
            d1, d2 = e1.imag / m1.imag, e2.imag / m2.imag
            rel = np.abs(d1 - d2) / np.abs(d2)
            row.update(dshift_med=float(np.median(rel)), dshift_max=float(rel.max()), dshift_min_eig=float(rel[0]),
                       dshift_low10=float(np.median(rel[:10])), truth_resid=float(max(r1.max(), r2.max())), sum_v=float(v.sum()))
    return row


if __name__ == "__main__":
    jobs = [(r, i) for r in RATIOS for i in range(REPS)]
    out = Path(__file__).resolve().parents[1] / "results" / "demean_check.csv"
    rows = []
    with Pool(PROCS) as pool:
        for i, row in enumerate(pool.imap_unordered(one, jobs)):
            rows.append(row)
            if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                pd.DataFrame(rows).sort_values(["ratio", "rep"]).to_csv(out, index=False)
                print(i + 1, "of", len(jobs), flush=True)
    d = pd.DataFrame(rows)
    for r, g in d.groupby("ratio"):
        print(r, {c: round(float((g[c] < 0.1).mean()), 3) for c in g if c.startswith("minr")},
              {c: round(float(g[c].mean()), 4) for c in g if c.startswith("gmv")},
              "dshift med", g.dshift_med.median(), "max", g.dshift_max.max(), "low10", g.dshift_low10.median(), flush=True)
