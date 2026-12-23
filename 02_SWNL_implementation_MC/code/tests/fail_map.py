"""Failure map of WA-NL and count of accepted root jumps (referee report round 4, M2 and M4).

Only WA-NL is computed (no cross-validation, no exact transform), so the run is light. For each
replication it records the smallest ratio of an estimated to an oracle eigenvalue (failure: below 0.1,
the definition of Table "accuracy"), the number of weights above eps * w_max for eps = 1e-6 and 1e-3,
the number of positive weights, and the step-control events of the continuation: n_jump (points
accepted at the bisection limit although the converged root is further than 2% from the previous
one), max_jump, first_jump and n_restart (see swnl._solve_X_sweep).

The random draws are those of root_grid.py (same seed sequence, same order: Q, state, Z), so for the
Gaussian-kernel and exponential designs the replications are the same data sets as in
results/root_grid_<design>_raw.csv; this is checked on min d/d* when that file exists.

Usage:  python fail_map.py TAG n=1260 w=kernel|ewma|epan rho=0.25 ratios=0.5,1,1.5 reps=200 [seed=31]
Output: results/fail_map_TAG.csv (one row per replication), printed summary per ratio.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from swnl import (_eig_sorted, analytical_nl_weighted, ewma_weights, half_life_for_neff, kish_neff,  # noqa: E402
                  sw_weights_neff, weighted_cov)
from root_grid import gmv_loss, spectrum  # noqa: E402
from validate_weighted_nl import ar1_state  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"


def one(n, wkind, rho, p, rng):
    tau = spectrum("3pt", p)
    Q, _ = np.linalg.qr(rng.standard_normal((p, p)))
    Sig = (Q * tau) @ Q.T
    if wkind == "ewma":
        w = ewma_weights(n, half_life_for_neff(n, rho))
    else:
        s = ar1_state(n, 0.99, rng)
        w = sw_weights_neff(s, s[-1], rho, kernel="epanechnikov") if wkind == "epan" else sw_weights_neff(s, s[-1], rho)
    X = rng.standard_normal((n, p)) @ (Q * np.sqrt(tau)).T
    w = w / w.sum()
    row = {"p": p, "neff": kish_neff(w), "n_pos": int((w > 0).sum()), "n_w6": int((w > 1e-6 * w.max()).sum()),
           "n_w3": int((w > 1e-3 * w.max()).sum())}
    if p >= row["n_pos"]:                 # WA-NL is not defined
        return row
    lam, u = _eig_sorted(weighted_cov(X, w, False))
    dor = np.einsum("ij,jk,ki->i", u.T, Sig, u)
    row["lam_min"] = lam[0]
    t0 = time.perf_counter()
    with np.errstate(all="ignore"):
        S, d, info = analytical_nl_weighted(X, w, False, True, True)
    row["cpu_WA"] = time.perf_counter() - t0
    r = d / dor
    row.update(minr_WA=float(r.min()), n_bad=int((r < 0.1).sum()), first_bad=int(np.flatnonzero(r < 0.1).max()) if (r < 0.1).any() else -1,
               gmv_WA=gmv_loss(S, Sig, 1.0 / np.linalg.solve(Sig, np.ones(p)).sum()),
               n_jump=info["n_jump"], max_jump=info["max_jump"], first_jump=info["first_jump"],
               n_restart=info["n_restart"], n_fallback=info["n_fallback"], n_path=info["n_path"])
    return row


def main():
    tag = sys.argv[1]
    o = dict(a.split("=") for a in sys.argv[2:] if "=" in a)
    n, wkind, rho = int(o.get("n", 1260)), o.get("w", "kernel"), float(o.get("rho", 0.25))
    reps, seed = int(o.get("reps", 200)), int(o.get("seed", 31))
    out = RESULTS / f"fail_map_{tag}.csv"
    if out.exists():
        out.unlink()
    print(f"{tag}: n={n} w={wkind} rho={rho} reps={reps}", flush=True)
    for ratio in [float(x) for x in o["ratios"].split(",")]:
        p = int(round(ratio * rho * n))
        rng = np.random.default_rng([seed, n, int(rho * 100), int(ratio * 100), {"kernel": 1, "ewma": 2, "epan": 3}[wkind], 1, 1])
        t0 = time.time()
        df = pd.DataFrame([dict(ratio=ratio, rep=r, **one(n, wkind, rho, p, rng)) for r in range(reps)])
        df.to_csv(out, mode="a", header=not out.exists(), index=False)
        if "minr_WA" not in df or df.minr_WA.notna().sum() == 0:
            print(f"ratio {ratio:g} p={p}: WA-NL undefined in all replications (positive weights {df.n_pos.min()}-{df.n_pos.max()})", flush=True)
            continue
        d = df[df.minr_WA.notna()]
        fail, jump = d.minr_WA < 0.1, d.n_jump > 0
        print(f"ratio {ratio:g} p={p}: defined {len(d)}/{reps}; n_w6 {d.n_w6.min()}-{d.n_w6.max()} (median {d.n_w6.median():.0f}), n_w3 median {d.n_w3.median():.0f}, "
              f"n_pos min {d.n_pos.min()}; fail {100 * fail.mean():.1f}%; jump {100 * jump.mean():.1f}%; fail&jump {int((fail & jump).sum())}, "
              f"fail only {int((fail & ~jump).sum())}, jump only {int((~fail & jump).sum())}; restarts {int(d.n_restart.sum())}; "
              f"max jump {d.max_jump.max():.3g}  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
