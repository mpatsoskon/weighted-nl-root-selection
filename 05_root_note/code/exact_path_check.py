"""Referee C2: why does the continuation rule err with the EXACT transform at 2.5-3 n_eff (state-kernel weights)?
Replays the draws of root_grid.py (tags x100_*) for selected replications, recomputes the exact a(lambda_i) at the
sample eigenvalues (truth.true_k2) and the branch points of the weights (branch_points.py), and records the relative
distance of the exact path from the nearest branch point, delta_exact = min_ij |a(lambda_i) - a_j| / |a(lambda_i)|.
Selected: every replication with a wrong root and the first CTRL replications without one.
Usage: python exact_path_check.py TAG n=... ratio=... [ctrl=20]     (TAG as in root_grid, e.g. main_kernel)"""
import sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path[:0] = ["../../02_SWNL_implementation_MC/code", "../../02_SWNL_implementation_MC/code/tests"]
sys.path.append("../../01_novelty_data_replication/code")
import root_grid as RG
from truth import true_k2
from branch_points import branch_points

TAG = sys.argv[1]; o = dict(a.split("=") for a in sys.argv[2:])
N, RATIO, CTRL, RHO = int(o["n"]), float(o["ratio"]), int(o.get("ctrl", 20)), 0.25
RES = "../../02_SWNL_implementation_MC/results/"


def replay():
    """The data of every replication of the row, drawn exactly as root_grid.one draws them."""
    p = int(round(RATIO * RHO * N))
    rng = np.random.default_rng([31, N, int(RHO * 100), int(RATIO * 100), 1, 1, 1])
    tau = RG.spectrum("3pt", p)
    for r in range(100):
        Q, _ = np.linalg.qr(rng.standard_normal((p, p)))
        s = RG.ar1_state(N, 0.99, rng); w = RG.sw_weights_neff(s, s[-1], RHO)
        Z = rng.standard_normal((N, p))
        yield r, p, tau, w, Z @ (Q * np.sqrt(tau)).T


def job(args):
    r, p, tau, w, X = args
    lam = np.clip(RG._eig_sorted(RG.weighted_cov(X, w, False))[0], 1e-300, None)
    t0 = time.perf_counter()
    k, e, m, a, res = true_k2(lam, w, p, tau)
    wp = w[w > 0]
    z, abp, bres = branch_points(wp, p, rel_floor=1e-30)
    good = (bres < 1e-8) & (z.imag > 0)
    D = np.abs(a[:, None] - abp[good][None, :]) / np.abs(a)[:, None]
    i, j = np.unravel_index(np.argmin(D), D.shape)
    return dict(rep=r, p=p, n_w6=int((w > 1e-6 * w.max()).sum()), lam_min=lam[0] / lam[-1], truth_resid=res.max(),
                delta_exact=D[i, j], i_delta=i, n_bp=int(good.sum()), cpu=time.perf_counter() - t0)


if __name__ == "__main__":
    g = RG.load_raw(RES + f"root_grid_x100_{TAG}_r{o['ratio']}_raw.csv")
    g = g[g.truth_resid <= 1e-6]
    sel = set(g[g.wrong_exact_sweep > 0].rep) | set(g[g.wrong_exact_sweep == 0].rep[:CTRL])
    todo = [x for x in replay() if x[0] in sel]
    with Pool(int(o.get("procs", 10))) as pool:
        rows = pool.map(job, todo)
    d = pd.DataFrame(rows).merge(g[["rep", "wrong_exact_sweep"]], on="rep")
    d.to_csv(f"../results/exact_path_{TAG}_r{o['ratio']}.csv", index=False)
    print(d.groupby(d.wrong_exact_sweep > 0).delta_exact.describe())
