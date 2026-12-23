"""Round 3: root rules and estimators against the truth over a grid of designs.

For each design (n, weights, rho, population spectrum, innovation distribution) and each ratio p / n_eff:
  on every replication (model-free metrics, kernel estimate of the Stieltjes transform):
      PRIAL, min_i d_i / d*_i and GMV loss (variance of the estimated GMV portfolio under the true Sigma,
      relative to the true GMV portfolio) of
        WA    WA-NL with the continuation rule (root="sweep")
        Kish  Kish shortcut (only if p < n_eff - 1)
        KishX extended Kish formula (any p / n_eff)
        CV    cross-validated eigenvalues (K folds)
        LS    weighted linear shrinkage
        OR    oracle eigenvalues u_i' Sigma u_i (reference)
  on the first EXACT replications (root selection against the true root of the coupled system):
      share of eigenvalues with a wrong root (relative distance from the true root > 1% with the exact
      Stieltjes transform, > 50% with the kernel estimate) for
        sweep   continuation rule
        kish    Kish-anchored Newton at every eigenvalue
        maxim   the root with the largest Im(a/X) among ALL roots (suggested by a referee; all roots are
                the eigenvalues of diag(-p w a) + sqrt(w) sqrt(w)'; only with --maxim, on every 4th eigenvalue)

Usage: python root_grid.py TAG n={1260} w={kernel|ewma} rho=0.25 spec={3pt|cont} dist={gauss|t5}
                           ratios=0.5,1,1.5 reps=200 exact=10 [--maxim] [K=5] [seed=31]
Writes results/root_grid_{TAG}.csv (one row per ratio) and results/root_grid_{TAG}_raw.csv (one row per
replication), appended as each ratio finishes.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from swnl import (_eig_sorted, _solve_X, _solve_X_sweep, analytical_nl_weighted, cv_nl_weighted, ewma_weights,  # noqa
                  half_life_for_neff, kernel_a, kish_neff, lead_points, sw_weights_neff, swnl_kish,
                  weighted_cov, weighted_linear_shrinkage)
from truth import true_k2  # noqa: E402
from validate_weighted_nl import ar1_state  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"


def spectrum(spec, p):
    if spec == "3pt":                       # 20% at 1, 40% at 3, 40% at 10
        return np.r_[np.ones(p // 5), 3 * np.ones(2 * p // 5), 10 * np.ones(p - p // 5 - 2 * p // 5)]
    if spec == "cont":                      # uniform on [1, 10]: no gaps in the population spectrum
        return 1.0 + 9.0 * (np.arange(p) + 0.5) / p
    raise ValueError(spec)


def gmv_loss(S_hat, Sig, g0):
    w = np.linalg.solve(S_hat, np.ones(S_hat.shape[0]))
    w /= w.sum()
    return float(w @ Sig @ w) / g0


def one(n, wkind, rho, spec, dist, p, rng, exact, maxim, K):
    tau = spectrum(spec, p)
    Q, _ = np.linalg.qr(rng.standard_normal((p, p)))
    Sig = (Q * tau) @ Q.T
    if wkind == "ewma":
        w = ewma_weights(n, half_life_for_neff(n, rho))
    else:
        s = ar1_state(n, 0.99, rng)
        w = sw_weights_neff(s, s[-1], rho)
    Z = rng.standard_normal((n, p)) if dist == "gauss" else rng.standard_t(5, (n, p)) / np.sqrt(5.0 / 3.0)
    X = Z @ (Q * np.sqrt(tau)).T
    Sw = weighted_cov(X, w, False)
    lam, u = _eig_sorted(Sw)
    dor = np.einsum("ij,jk,ki->i", u.T, Sig, u)
    Sor = (u * dor) @ u.T
    fr = lambda A: np.linalg.norm(A - Sig) ** 2
    base = fr(Sw) - fr(Sor)
    g0 = 1.0 / np.linalg.solve(Sig, np.ones(p)).sum()
    neff = kish_neff(w)
    row = {"p": p, "neff": neff, "lam_min": lam[0], "n_w6": int((w > 1e-6 * w.max()).sum())}
    est = {}
    t0 = time.perf_counter()
    with np.errstate(all="ignore"):
        est["WA"], d_wa, info = analytical_nl_weighted(X, w, False, True, True)
    row["cpu_WA"] = time.perf_counter() - t0
    row["restart_WA"], row["fallback_WA"], row["path_WA"] = info["n_restart"], info["n_fallback"], info["n_path"]
    with np.errstate(all="ignore"):
        if p < neff - 1:
            est["Kish"] = swnl_kish(X, w, False, True)
        est["KishX"] = swnl_kish(X, w, False, True, extend=True)
        t0 = time.perf_counter()
        est["CV"] = cv_nl_weighted(X, w, K=K, demean=False, return_eigs=True)
        row["cpu_CV"] = time.perf_counter() - t0
    est["WA"] = (est["WA"], d_wa)
    for k, (S, d) in est.items():
        row[f"prial_{k}"] = (fr(Sw) - fr(S)) / base
        row[f"minr_{k}"] = float(np.min(d / dor))
        row[f"eigerr_{k}"] = float(np.linalg.norm(d - dor) / np.linalg.norm(dor))
        row[f"gmv_{k}"] = gmv_loss(S, Sig, g0)
    S = weighted_linear_shrinkage(X, w, False)
    row["prial_LS"], row["gmv_LS"] = (fr(Sw) - fr(S)) / base, gmv_loss(S, Sig, g0)
    row["gmv_OR"] = gmv_loss(Sor, Sig, g0)
    if exact:
        lam_c = np.clip(lam, 1e-300, None)
        h = neff ** (-1.0 / 3.0)
        xl = np.r_[lam_c[-1] * np.geomspace(30.0, 1.5, 12), lead_points(lam_c, h)]
        k, e, m, a, res = true_k2(np.r_[lam_c, xl], w, p, tau)
        kk = k[:p]
        row["truth_resid"] = float(res.max())
        afun = lambda x_: true_k2(np.array([x_]), w, p, tau)[3][0]
        wrong = lambda Xv, tol: float(np.mean(~(np.abs(Xv - kk) <= tol * np.abs(kk))))
        with np.errstate(all="ignore"):
            t0 = time.perf_counter()
            st = {}
            Xs = _solve_X_sweep(w, p, a[:p], a[p:], stats=st, afun=afun, x=lam_c, x_lead=xl)[0]
            row["cpu_exact_sweep"] = time.perf_counter() - t0
            row["wrong_exact_sweep"], row["restart_exact_sweep"] = wrong(Xs, 0.01), st["n_restart"]
            row["wrong_exact_kish"] = wrong(_solve_X(w, p, a[:p])[0], 0.01)
            row["wrong_kernel_sweep"] = wrong(info["X"], 0.5)
            ak = kernel_a(lam_c, h)
            Xk = _solve_X(w, p, ak)[0]
            row["wrong_kernel_kish"] = wrong(Xk, 0.5)
            dk = (ak / Xk).imag / (ak - 1).imag * lam_c          # WA-NL with the Kish-anchored rule
            ok = np.isfinite(dk) & (dk > 0)
            row["minr_WAkish"] = float(np.min(np.where(ok, dk, np.inf) / dor))
            if maxim:
                idx = np.arange(0, p, 4)
                hit_e = hit_k = 0
                sq = np.sqrt(w)
                for i in idx:
                    for av, tol, which in ((a[i], 0.01, "e"), (ak[i], 0.5, "k")):
                        r = np.linalg.eigvals(np.diag(-p * w * av).astype(complex) + np.outer(sq, sq))
                        j = np.argmax((av / r).imag)
                        good = abs(r[j] - kk[i]) <= tol * abs(kk[i])
                        if which == "e":
                            hit_e += good
                        else:
                            hit_k += good
                row["wrong_exact_maxim"], row["wrong_kernel_maxim"] = 1 - hit_e / idx.size, 1 - hit_k / idx.size
    return row


def load_raw(path):
    """Read a raw file. Files written before 15 Dec 2026 13:30 have rows without the four Kish-shortcut
    fields when p >= n_eff - 1 (the shortcut is undefined), appended under the header of the first
    ratio; such rows are realigned here. Files written later are rectangular."""
    import csv
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    head = rows[0]
    no_kish = [c for c in head if not c.endswith("_Kish")]
    out = []
    for r in rows[1:]:
        if r == head:
            continue
        cols = head if len(r) == len(head) else no_kish
        assert len(r) == len(cols), (path, len(r), len(head))
        out.append(dict(zip(cols, r)))
    df = pd.DataFrame(out, columns=head)
    return df.apply(pd.to_numeric, errors="coerce")


def summarise(df, ratio, p, reps):
    num = df.drop(columns=["rep"])
    s = {"ratio": ratio, "p": p, "neff": df.neff.mean(), "reps": reps,
         "exact_reps": int(df["truth_resid"].notna().sum()) if "truth_resid" in df else 0}
    for c in num.columns:
        if c in ("ratio", "p", "neff"):
            continue
        v = num[c].dropna()
        if c.startswith("minr") or c in ("lam_min", "n_w6"):
            s[c] = v.min() if len(v) else np.nan
        else:
            s[c] = v.mean() if len(v) else np.nan
            s[c + "_se"] = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    s["fail_WA"] = float((df["minr_WA"] < 0.1).mean())           # share of replications with a near-zero eigenvalue
    s["fail_CV"] = float((df["minr_CV"] < 0.1).mean())
    for k in ("Kish", "KishX", "CV", "LS"):            # paired differences against WA-NL
        for mtr in ("prial", "gmv"):
            if f"{mtr}_{k}" in df:
                dd = (df[f"{mtr}_WA"] - df[f"{mtr}_{k}"]).dropna()
                s[f"d{mtr}_WA_{k}"] = dd.mean() if len(dd) > 1 else np.nan
                s[f"d{mtr}_WA_{k}_se"] = dd.std(ddof=1) / np.sqrt(len(dd)) if len(dd) > 1 else np.nan
    return s


def resummarise(tag):
    """Rebuild root_grid_{tag}.csv (and a rectangular raw file) from the raw file."""
    raw_f, sum_f = RESULTS / f"root_grid_{tag}_raw.csv", RESULTS / f"root_grid_{tag}.csv"
    df = load_raw(raw_f)
    rows = [summarise(g, ratio, int(g.p.iloc[0]), len(g)) for ratio, g in df.groupby("ratio", sort=False)]
    df.to_csv(raw_f, index=False)
    pd.DataFrame(rows).to_csv(sum_f, index=False)
    return pd.DataFrame(rows), df


KISH_COLS = ["prial_Kish", "minr_Kish", "eigerr_Kish", "gmv_Kish"]


def main():
    tag = sys.argv[1]
    if "--resummarise" in sys.argv:
        print(resummarise(tag)[0].to_string())
        return
    o = dict(a.split("=") for a in sys.argv[2:] if "=" in a)
    n, wkind, rho = int(o.get("n", 1260)), o.get("w", "kernel"), float(o.get("rho", 0.25))
    spec, dist = o.get("spec", "3pt"), o.get("dist", "gauss")
    ratios = [float(x) for x in o["ratios"].split(",")]
    reps, exact, K, seed = int(o.get("reps", 100)), int(o.get("exact", 5)), int(o.get("K", 5)), int(o.get("seed", 31))
    maxim = "--maxim" in sys.argv
    raw_f, sum_f = RESULTS / f"root_grid_{tag}_raw.csv", RESULTS / f"root_grid_{tag}.csv"
    for f in (raw_f, sum_f):
        if f.exists():
            f.unlink()
    print(f"{tag}: n={n} w={wkind} rho={rho} spec={spec} dist={dist} reps={reps} exact={exact} K={K}", flush=True)
    cols, sums = None, []
    for ratio in ratios:
        p = int(round(ratio * rho * n))
        rng = np.random.default_rng([seed, n, int(rho * 100), int(ratio * 100), {"kernel": 1, "ewma": 2}[wkind],
                                     {"3pt": 1, "cont": 2}[spec], {"gauss": 1, "t5": 2}[dist]])
        t0 = time.time()
        rows = [dict(ratio=ratio, rep=r, **one(n, wkind, rho, spec, dist, p, rng, r < exact, maxim, K)) for r in range(reps)]
        df = pd.DataFrame(rows)
        for c in KISH_COLS:                      # the shortcut is undefined for p >= n_eff - 1: keep the columns, empty
            if c not in df:
                df[c] = np.nan
        if cols is None:
            cols = list(df.columns)
        df = df.reindex(columns=cols + [c for c in df.columns if c not in cols])
        df.to_csv(raw_f, mode="a", header=not raw_f.exists(), index=False)
        s = summarise(df, ratio, p, reps)
        sums.append(s)
        pd.DataFrame(sums).to_csv(sum_f, index=False)
        msg = f"ratio {ratio} p={p}: PRIAL WA {s['prial_WA']:.3f} CV {s['prial_CV']:.3f} KishX {s['prial_KishX']:.3f} | GMV WA {s['gmv_WA']:.3f} CV {s['gmv_CV']:.3f} KishX {s['gmv_KishX']:.3f} OR {s['gmv_OR']:.3f} | minr WA {s['minr_WA']:.2g} fail {100*s['fail_WA']:.1f}%"
        if exact:
            msg += f" | wrong exact sweep {100*s['wrong_exact_sweep']:.1f} kish {100*s['wrong_exact_kish']:.1f}; kernel sweep {100*s['wrong_kernel_sweep']:.1f} kish {100*s['wrong_kernel_kish']:.1f}"
            if maxim:
                msg += f"; maxIm exact {100*s['wrong_exact_maxim']:.0f} kernel {100*s['wrong_kernel_maxim']:.0f}"
        print(msg + f"  [{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
