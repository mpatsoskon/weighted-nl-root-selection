"""Referee round 2, R2-3: are the errors of the continuation rule with the EXACT transform (root_grid.py, tags x100_*,
state-kernel weights at 2.5 and 3 n_eff) errors of following the path, or of the reference root, which is computed
at height z = x(1 + eta i), eta = 1e-4?  For every replication with an error the exact sweep of root_grid.one is
repeated in three variants:
  base : eta 1e-4, max_root_step 2%   (reproduces root_grid)
  step : eta 1e-4, max_root_step 0.2%
  eta  : eta 1e-6 (a, lead values and reference all at that height), max_root_step 2%
and the share of eigenvalues with a wrong root (relative difference > 1% from the reference of the same height) is
recorded, with the residual of the reference. Usage: python exact_rerun.py [procs=10] [lim=K: smoke test on K replications]"""
import sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
if "n=0" not in sys.argv:
    sys.argv = [sys.argv[0], "x", "n=0", "ratio=0"] + [a for a in sys.argv[1:] if "=" in a]
exec(open("exact_path_check.py").read().split("if __name__")[0])
from swnl import _solve_X_sweep, lead_points, kish_neff

ROWS = [("main_kernel", 1260, 2.5), ("main_kernel", 1260, 3.0), ("n630_kernel", 630, 2.5), ("n630_kernel", 630, 3.0)]
VARIANTS = [("base", 1e-4, 0.02), ("step", 1e-4, 0.002), ("eta", 1e-6, 0.02)]


def replay_row(n, ratio):
    global N, RATIO
    N, RATIO = n, ratio
    return list(replay())


def job(args):
    tag, ratio, r, p, tau, w, X = args
    lam = np.clip(RG._eig_sorted(RG.weighted_cov(X, w, False))[0], 1e-300, None)
    neff = kish_neff(w); h = neff ** (-1.0 / 3.0)
    xl = np.r_[lam[-1] * np.geomspace(30.0, 1.5, 12), lead_points(lam, h)]
    out = dict(tag=tag, ratio=ratio, rep=r, p=p)
    for name, eta, step in VARIANTS:
        t0 = time.perf_counter()
        k, e, m, a, res = true_k2(np.r_[lam, xl], w, p, tau, eta_rel=eta)
        kk = k[:p]
        afun = lambda x_: true_k2(np.array([x_]), w, p, tau, eta_rel=eta)[3][0]
        st = {}
        with np.errstate(all="ignore"):
            Xs = _solve_X_sweep(w, p, a[:p], a[p:], stats=st, afun=afun, x=lam, x_lead=xl, max_root_step=step)[0]
        bad = ~(np.abs(Xs - kk) <= 0.01 * np.abs(kk))
        out.update({f"wrong_{name}": float(bad.mean()), f"resid_{name}": float(res[:p].max()),
                    f"jump_{name}": st.get("n_jump", np.nan), f"path_{name}": st.get("n_path", np.nan),
                    f"cpu_{name}": time.perf_counter() - t0})
    return out


if __name__ == "__main__":
    todo = []
    for tag, n, ratio in ROWS:
        g = RG.load_raw(RES + f"root_grid_x100_{tag}_r{ratio:g}_raw.csv")
        g = g[(g.truth_resid <= 1e-6) & (g.wrong_exact_sweep > 0)]
        todo += [(tag, ratio) + x for x in replay_row(n, ratio) if x[0] in set(g.rep)]
    if int(o.get("lim", 0)):                 # smoke test: the first few replications only, to a separate file
        todo = todo[-int(o["lim"]):]
    out = "../results/exact_rerun" + ("_smoke" if int(o.get("lim", 0)) else "") + ".csv"
    print(len(todo), "replications", flush=True)
    rows = []
    with Pool(int(o.get("procs", 10))) as pool:
        for i, row in enumerate(pool.imap_unordered(job, todo)):
            rows.append(row); pd.DataFrame(rows).to_csv(out, index=False)
            print(i + 1, row["tag"], row["ratio"], row["rep"], {v: round(row[f"wrong_{v}"], 4) for v, _, _ in VARIANTS}, flush=True)
    print("done")
