"""Root selection against the truth.

1. count_admissible(): for small random problems, compute ALL roots of sum_k w_k/(X + p w_k a) = 1
   and count how many satisfy Im(a/X) > 0 (claim to check: all of them, whenever Im a > 0).
2. grid(): with known population spectrum H and weights, solve the coupled system (A1)
       k = sum_k w_k / (1 + p w_k e),   e = int t dH(t) / (k t - z)
   on z = lambda_i + i*eta (continuation in eta, unique solution with Im e > 0) and compare with
   the root selected by the Kish-anchored Newton rule
     (a) fed with the exact a(z) = 1 + z m(z)      -> pure root-selection error
     (b) fed with the kernel estimate (WA-NL)      -> root selection + kernel error
   over a dense grid of p / n_eff, with standard errors over replications.

Usage: python root_truth.py count
       python root_truth.py grid {kernel|ewma} RHO REPS [RATIO,RATIO,...]
       python root_truth.py rules {kernel|ewma} RHO REPS RATIO,RATIO,...
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from swnl import (_solve_X, analytical_nl_weighted, ewma_weights, half_life_for_neff, kish_neff,  # noqa: E402
                  sw_weights_neff, swnl_kish, weighted_cov)
from validate_weighted_nl import ar1_state, frob, population  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"
TAU = np.array([1.0, 3.0, 10.0])


def count_admissible(n_prob=2000, seed=1):
    rng = np.random.default_rng(seed)
    tot = adm = 0
    for _ in range(n_prob):
        n = int(rng.integers(3, 11))
        w = rng.dirichlet(np.full(n, rng.uniform(0.3, 3.0)))
        p = n * rng.uniform(0.2, 3.0)
        a = complex(rng.normal(), abs(rng.normal()) + 1e-3)
        # sum_k w_k prod_{j != k}(X + p w_j a) - prod_j (X + p w_j a) = 0
        full = np.poly(-p * w * a)
        num = np.zeros(n, complex)
        for k in range(n):
            num += w[k] * np.poly(np.delete(-p * w * a, k))
        roots = np.roots(full - np.r_[0.0, num])
        resid = np.abs(np.array([(w / (X + p * w * a)).sum() - 1 for X in roots]))
        roots = roots[resid < 1e-6]
        tot += roots.size
        adm += int(np.sum((a / roots).imag > 0))
    print(f"{n_prob} random problems (n = 3..10, Im a > 0): {adm} of {tot} roots satisfy Im(a/X) > 0")


def hshares(p):
    k1, k2 = p // 5, 2 * p // 5
    return np.array([k1, k2, p - k1 - k2]) / p


def true_k(lam, w, p, eta_rel=1e-4):
    """Unique C+ solution of (A1) at z = lam + i*eta_rel*lam, by Newton in e with continuation in eta."""
    hs = hshares(p)
    pw = p * w

    def F(e, z):
        den = 1.0 + pw[None, :] * e[:, None]
        k = (w[None, :] / den).sum(axis=1)
        dk = -(w[None, :] * pw[None, :] / den ** 2).sum(axis=1)
        q = k[:, None] * TAU[None, :] - z[:, None]
        f = e - (hs * TAU / q).sum(axis=1)
        df = 1.0 + dk * (hs * TAU ** 2 / q ** 2).sum(axis=1)
        return f, df, k

    e = None
    for r in np.geomspace(1e3, eta_rel, 80):
        z = lam * (1 + 1j * r)
        if e is None:
            e = -TAU @ hs / z                      # |z| large: e ~ -tr(Sigma)/(p z)
        for _ in range(200):
            f, df, k = F(e, z)
            step = f / df
            t = np.ones(lam.size)
            for _ in range(30):                    # stay in C+ and do not increase the residual
                en = e - t * step
                fn = F(en, z)[0]
                bad = (en.imag <= 0) | (np.abs(fn) > np.abs(f) + 1e-15)
                if not bad.any():
                    break
                t = np.where(bad, t / 2, t)
            e = np.where(bad, e, en)
            if np.max(np.abs(F(e, z)[0])) < 1e-12:
                break
    f, _, k = F(e, z)
    m = (hs / (k[:, None] * TAU[None, :] - z[:, None])).sum(axis=1)
    return k, e, m, z, np.abs(f)


def grid(kind, rho, reps, seed=11, only=None):
    n = 1260
    neff_t = rho * n
    ratios = [0.5, 0.8, 1.0, 1.2, 1.3, 1.4, 1.5, 1.6, 1.75, 1.9, 2.1, 2.5]
    if only:                                   # subset of ratios: separate seed and output file
        ratios, seed = only, seed + 1
    rng = np.random.default_rng([seed, int(rho * 100), {"kernel": 1, "ewma": 2}[kind]])
    rows = []
    hdr = ("p,neff,ratio,reps,prial,prial_se,prial_kish,prial_kish_se,eigerr,eigerr_se,wrong_exact,wrong_exact_se,"
           "wrong_kernel,wrong_kernel_se,fallback,min_ratio,cpu,truth_resid")
    print(hdr, flush=True)
    for ratio in ratios:
        p = int(round(ratio * neff_t))
        acc = {k: [] for k in ("prial", "pk", "err", "we", "wk", "fb", "mr", "cpu", "tr")}
        for _ in range(reps):
            Sig, half = population(p, rng)
            if kind == "ewma":
                w = ewma_weights(n, half_life_for_neff(n, rho))
            else:
                s = ar1_state(n, 0.99, rng)
                w = sw_weights_neff(s, s[-1], rho)
            X = rng.standard_normal((n, p)) @ half.T
            Sw = weighted_cov(X, w, False)
            t0 = time.perf_counter()
            with np.errstate(all="ignore"):
                sg, d, info = analytical_nl_weighted(X, w, False, True, True)
            acc["cpu"].append(time.perf_counter() - t0)
            u, lam = info["u"], info["lam"]
            dor = np.einsum("ij,jk,ki->i", u.T, Sig, u)
            Sor = (u * dor) @ u.T
            base = frob(Sw, Sig) - frob(Sor, Sig)
            acc["prial"].append((frob(Sw, Sig) - frob(sg, Sig)) / base)
            if p < info["neff"] - 1:
                acc["pk"].append((frob(Sw, Sig) - frob(swnl_kish(X, w, False), Sig)) / base)
            acc["err"].append(np.linalg.norm(d - dor) / np.linalg.norm(dor))
            acc["fb"].append(info["n_fallback"])
            acc["mr"].append(float(np.min(d / dor)))
            # truth
            k, e, m, z, res = true_k(lam, w, p)
            acc["tr"].append(float(res.max()))
            with np.errstate(all="ignore"):
                Xe, _ = _solve_X(w, p, 1.0 + z * m)                 # exact a, Kish-anchored Newton
                # kernel a: recompute the root WA-NL used
                from swnl import _density_hilbert
                f_, Hf_ = _density_hilbert(lam, info["neff"] ** (-1 / 3))
                Xk, _ = _solve_X(w, p, 1.0 + lam * np.pi * (Hf_ + 1j * f_))
            acc["we"].append(float(np.mean(~(np.abs(Xe - k) <= 0.01 * np.abs(k)))))
            acc["wk"].append(float(np.mean(~(np.abs(Xk - k) <= 0.5 * np.abs(k)))))
        ms = lambda v: (np.mean(v), np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else (np.nan, np.nan)
        row = [p, round(kish_neff(w)), ratio, reps, *ms(acc["prial"]), *ms(acc["pk"]), *ms(acc["err"]),
               *ms(acc["we"]), *ms(acc["wk"]), int(np.sum(acc["fb"])), float(np.min(acc["mr"])),
               float(np.mean(acc["cpu"])), float(np.max(acc["tr"]))]
        rows.append(row)
        print(",".join(f"{x:.4g}" if isinstance(x, float) else str(x) for x in row), flush=True)
    out = RESULTS / (f"root_truth_{kind}_rho{rho}" + ("_extra" if only else "") + ".csv")
    out.write_text(hdr + "\n" + "\n".join(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in r)
                                          for r in rows) + "\n")
    print("wrote", out)


def grid_rules(kind, rho, reps, ratios, seed=21):
    """Kish-anchored Newton against continuation along the spectrum (root="sweep"), on the same draws.
    Writes root_rules_{kind}_rho{rho}.csv; one row per ratio, appended as soon as it is finished."""
    from swnl import _density_hilbert, _solve_X_sweep
    n = 1260
    rng = np.random.default_rng([seed, int(rho * 100), {"kernel": 1, "ewma": 2}[kind]])
    out = RESULTS / f"root_rules_{kind}_rho{rho}.csv"
    cols = ["p", "neff", "ratio", "reps"]
    for r in ("kish", "sweep"):
        cols += [f"prial_{r}", f"prial_{r}_se", f"eigerr_{r}", f"eigerr_{r}_se", f"wrong_exact_{r}",
                 f"wrong_exact_{r}_se", f"wrong_kernel_{r}", f"wrong_kernel_{r}_se", f"fallback_{r}", f"min_ratio_{r}",
                 f"cpu_{r}"]
    cols += ["truth_resid"]
    if not out.exists():
        out.write_text(",".join(cols) + "\n")
    print(",".join(cols), flush=True)
    ms = lambda v: (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v))))
    for ratio in ratios:
        p = int(round(ratio * rho * n))
        acc = {r: {k: [] for k in ("prial", "err", "we", "wk", "fb", "mr", "cpu")} for r in ("kish", "sweep")}
        tr = []
        for _ in range(reps):
            Sig, half = population(p, rng)
            if kind == "ewma":
                w = ewma_weights(n, half_life_for_neff(n, rho))
            else:
                s = ar1_state(n, 0.99, rng)
                w = sw_weights_neff(s, s[-1], rho)
            X = rng.standard_normal((n, p)) @ half.T
            Sw = weighted_cov(X, w, False)
            k = None
            for r in ("kish", "sweep"):
                t0 = time.perf_counter()
                with np.errstate(all="ignore"):
                    sg, d, info = analytical_nl_weighted(X, w, False, True, True, root=r)
                acc[r]["cpu"].append(time.perf_counter() - t0)
                u, lam = info["u"], info["lam"]
                if k is None:
                    dor = np.einsum("ij,jk,ki->i", u.T, Sig, u)
                    base = frob(Sw, Sig) - frob((u * dor) @ u.T, Sig)
                    k, e, m, z, res = true_k(lam, w, p)
                    tr.append(float(res.max()))
                    f_, Hf_ = _density_hilbert(lam, info["neff"] ** (-1 / 3))
                    ak = 1.0 + lam * np.pi * (Hf_ + 1j * f_)
                solve = _solve_X if r == "kish" else _solve_X_sweep
                with np.errstate(all="ignore"):
                    Xe, Xk = solve(w, p, 1.0 + z * m)[0], solve(w, p, ak)[0]
                acc[r]["prial"].append((frob(Sw, Sig) - frob(sg, Sig)) / base)
                acc[r]["err"].append(np.linalg.norm(d - dor) / np.linalg.norm(dor))
                acc[r]["fb"].append(info["n_fallback"])
                acc[r]["mr"].append(float(np.min(d / dor)))
                acc[r]["we"].append(float(np.mean(~(np.abs(Xe - k) <= 0.01 * np.abs(k)))))
                acc[r]["wk"].append(float(np.mean(~(np.abs(Xk - k) <= 0.5 * np.abs(k)))))
        row = [p, round(kish_neff(w)), ratio, reps]
        for r in ("kish", "sweep"):
            A = acc[r]
            row += [*ms(A["prial"]), *ms(A["err"]), *ms(A["we"]), *ms(A["wk"]), int(np.sum(A["fb"])),
                    float(np.min(A["mr"])), float(np.mean(A["cpu"]))]
        row += [float(np.max(tr))]
        line = ",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row)
        with out.open("a") as fh:
            fh.write(line + "\n")
        print(line, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "count":
        count_admissible()
    elif sys.argv[1] == "rules":
        grid_rules(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), [float(x) for x in sys.argv[5].split(",")])
    else:
        grid(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]),
             only=[float(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else None)
