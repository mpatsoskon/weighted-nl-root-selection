"""Is a wrongly selected root separated from the correct one by a branch point? (referee round 5, M2)

In the replications of root_grid.py for which the true root is known (the first `exact` ones of each
design and ratio; same seed sequence, same draws), WA-NL with the continuation rule is computed with
the kernel estimate a_hat. At every eigenvalue we record the distance |a_hat - a| / |a| from the true
a and whether the selected root X_hat is wrong (more than 50% from the true root k, as in Table 2).
For the eigenvalues with a wrong root (at most `nmax` per replication, evenly spaced) and for the same
number with a correct root, the root is then followed along the straight segment
        a(t) = a_hat + t (a - a_hat),   t in [0, 1],
starting at X_hat, with the tangent predictor, damped Newton corrector and step control of the
continuation rule (a step is bisected in t while the root moves by more than 2%).
  * If the path ends at the true root k (within 1%), X_hat and k are the same branch over the segment:
    the root is "wrong" only because a_hat is far from a, and no branch point is involved.
  * If it ends at another root, continuation of the correct root along the closed curve formed by the
    true path, the segment and the kernel path does not return to its start, so the curve encloses a
    branch point of X(a): the kernel path passed on the other side of it.
The segment can itself pass close to a branch point; an accepted jump on the segment is recorded and
such cases are reported separately (undecided).

Usage:  python homotopy_check.py TAG n=1260 w=kernel rho=0.25 ratios=1.9,2.1,2.5 [exact=10] [nmax=60] [step=0.02] [kstep=0.02]
        step: step control on the segment; kstep: step control of the continuation along the kernel path
        (independent referee, 22/12/2026: both 0.002 checks that the loops are not artefacts of the 2% step).
Output: results/homotopy_TAG.csv (one row per examined eigenvalue), printed summary per ratio.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from swnl import _eig_sorted, analytical_nl_weighted, ewma_weights, half_life_for_neff, sw_weights_neff, weighted_cov  # noqa: E402
from root_grid import spectrum  # noqa: E402
from truth import true_k2  # noqa: E402
from validate_weighted_nl import ar1_state  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"


def follow(w, p, a0, X0, a1, max_root_step=0.02):
    """Follow the root of sum_k w_k / (X + p w_k a) = 1 from (a0, X0) along the segment to a1.
    Returns (X at a1, residual, number of accepted jumps, number of points)."""
    pw = p * w
    wpw = w * pw

    def newton(x_, ai):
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

    Xc, r0, invc = newton(complex(X0), complex(a0))          # polish the start
    tc, n_jump, n_pts, r = 0.0, 0, 1, r0
    stack = [1.0]
    while stack:
        tt = stack[-1]
        ac, at = a0 + tc * (a1 - a0), a0 + tt * (a1 - a0)
        q = invc * invc
        xp = Xc - (wpw @ q) / (w @ q) * (at - ac)
        xn, r, invn = newton(xp if np.isfinite(xp) else Xc, at)
        conv = np.isfinite(xn) and r < 1e-8
        small = conv and abs(xn - Xc) <= max_root_step * min(abs(Xc), abs(xn))
        if small or tt - tc <= 1e-12 or len(stack) > 48:
            if conv and not small:
                n_jump += 1
            if not conv:
                return complex("nan"), r, n_jump, n_pts
            tc, Xc, invc = tt, xn, invn
            stack.pop()
            n_pts += 1
        else:
            stack.append(0.5 * (tc + tt))
    return Xc, r, n_jump, n_pts


def main():
    tag = sys.argv[1]
    o = dict(a.split("=") for a in sys.argv[2:] if "=" in a)
    n, wkind, rho = int(o.get("n", 1260)), o.get("w", "kernel"), float(o.get("rho", 0.25))
    exact, nmax, seed = int(o.get("exact", 10)), int(o.get("nmax", 60)), int(o.get("seed", 31))
    step, kstep = float(o.get("step", 0.02)), float(o.get("kstep", 0.02))
    if kstep != 0.02:
        import swnl
        f0 = swnl._solve_X_sweep
        swnl._solve_X_sweep = lambda *aa, **kk: f0(*aa, **{**kk, "max_root_step": kstep})
    print(f"step {step} kstep {kstep}", flush=True)
    out = RESULTS / f"homotopy_{tag}.csv"
    if out.exists():
        out.unlink()
    print(f"{tag}: n={n} w={wkind} rho={rho} exact={exact} nmax={nmax}", flush=True)
    for ratio in [float(x) for x in o["ratios"].split(",")]:
        p = int(round(ratio * rho * n))
        rng = np.random.default_rng([seed, n, int(rho * 100), int(ratio * 100), {"kernel": 1, "ewma": 2}[wkind], 1, 1])
        rows = []
        for rep in range(exact):
            tau = spectrum("3pt", p)
            Q, _ = np.linalg.qr(rng.standard_normal((p, p)))
            if wkind == "ewma":
                w = ewma_weights(n, half_life_for_neff(n, rho))
            else:
                s = ar1_state(n, 0.99, rng)
                w = sw_weights_neff(s, s[-1], rho)
            X = rng.standard_normal((n, p)) @ (Q * np.sqrt(tau)).T
            w = w / w.sum()
            lam, _ = _eig_sorted(weighted_cov(X, w, False))
            lam = np.clip(lam, 1e-300, None)
            with np.errstate(all="ignore"):
                _, d, info = analytical_nl_weighted(X, w, False, True, True)
                k, e, m, a, res = true_k2(lam, w, p, tau)
            ah, Xh = info["a"], info["X"]
            wrong = ~(np.abs(Xh - k) <= 0.5 * np.abs(k))
            dist = np.abs(ah - a) / np.abs(a)
            iw, ir = np.flatnonzero(wrong), np.flatnonzero(~wrong)
            pick = lambda v, m_: v if v.size <= m_ else v[np.unique(np.linspace(0, v.size - 1, m_).round().astype(int))]
            sel = np.r_[pick(iw, nmax), pick(ir, max(min(nmax, iw.size), 5))] if iw.size else pick(ir, 5)
            for i in sel:
                with np.errstate(all="ignore"):
                    Xe, r, nj, npts = follow(w, p, ah[i], Xh[i], a[i], max_root_step=step)
                rows.append(dict(ratio=ratio, rep=rep, i=int(i), p=p, lam=lam[i], wrong=bool(wrong[i]), dist=float(dist[i]),
                                 im_a=float(a[i].imag), im_ah=float(ah[i].imag), end_true=bool(abs(Xe - k[i]) <= 0.01 * abs(k[i])),
                                 end_rel=float(abs(Xe - k[i]) / abs(k[i])), resid=float(r), n_jump=nj, n_pts=npts,
                                 n_wrong=int(iw.size), truth_resid=float(res.max()),
                                 med_dist_wrong=float(np.median(dist[wrong])) if iw.size else np.nan,
                                 med_dist_right=float(np.median(dist[~wrong])) if ir.size else np.nan))
            print(f"  ratio {ratio:g} rep {rep}: wrong {iw.size}/{p}", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(out, mode="a", header=not out.exists(), index=False)
        for flag, lab in ((True, "wrong-root eigenvalues"), (False, "correct-root eigenvalues")):
            x = df[df.wrong == flag]
            if x.empty:
                print(f"ratio {ratio:g} p={p}: no {lab} examined", flush=True)
                continue
            clean = x[(x.n_jump == 0) & np.isfinite(x.end_rel)]
            print(f"ratio {ratio:g} p={p}: {lab}: examined {len(x)} in {x.rep.nunique()} replications; |a_hat-a|/|a| median {x.dist.median():.3g} "
                  f"(quartiles {x.dist.quantile(.25):.3g}-{x.dist.quantile(.75):.3g}); segment without jump {len(clean)}, of which end at the true root "
                  f"{int(clean.end_true.sum())}, at another root {int((~clean.end_true).sum())}; with jump or not converged {len(x) - len(clean)}", flush=True)


if __name__ == "__main__":
    main()
