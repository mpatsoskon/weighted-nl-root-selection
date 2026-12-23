"""Does the distance of the branch points from the kernel path predict failures of WA-NL?

Design of the baseline (Appendix B): n = 1260, rho = 0.25, Gaussian data with population eigenvalues 1, 3, 10
(20/40/40 %), Haar eigenvectors, state-kernel weights on an independent AR(1) state (phi = 0.99), fresh seeds.
Per replication: WA-NL (continuation rule), oracle d*, failure (min d/d* < 0.1), lambda_min(S_w)/lambda_max,
n_6, and the branch points of the weights (branch_points.branch_points). Distances are relative: |a_hat_i - a_j| / |a_hat_i|.
Usage: python branch_diag_mc.py TAG ratios=1.5,1.9,2.1,2.5 reps=200 [n=1260] [w=kernel|ewma]"""
import sys, time, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, "../../02_SWNL_implementation_MC/code")
import types                                   # swnl imports covest.dcc_nl for DCC only; not used here
_stub = types.ModuleType("covest.dcc_nl")
_stub.dcc_forecast_Q = _stub.fit_dcc_composite = _stub.fit_garch11 = None
sys.modules["covest.dcc_nl"] = _stub
import swnl
from branch_points import branch_points

ARGS = dict(a.split("=") for a in sys.argv[2:])
TAG = sys.argv[1]
N = int(ARGS.get("n", 1260)); RHO = float(ARGS.get("rho", 0.25)); WT = ARGS.get("w", "kernel")
RATIOS = [float(x) for x in ARGS.get("ratios", "1.5,1.9,2.1,2.5").split(",")]
REPS = int(ARGS.get("reps", 200)); SEED = int(ARGS.get("seed", 20261220))


def weights(rng):
    if WT == "ewma":
        return swnl.ewma_weights(N, half_life=swnl.half_life_for_neff(N, RHO))
    s = np.zeros(N + 200)
    e = rng.normal(size=N + 200)
    for k in range(1, N + 200):
        s[k] = 0.99 * s[k - 1] + e[k]
    s = s[200:]
    return swnl.sw_weights_neff(s, s[-1], RHO)


def one(job):
    ratio, rep = job
    rng = np.random.default_rng([SEED, int(round(100 * ratio)), rep])
    w = weights(rng)
    neff = swnl.kish_neff(w)
    p = int(round(ratio * neff))
    tau = np.r_[np.ones(int(0.2 * p)), 3 * np.ones(int(0.4 * p))]
    tau = np.r_[tau, 10 * np.ones(p - tau.size)]
    Q, R = np.linalg.qr(rng.normal(size=(p, p)))
    Q = Q * np.sign(np.diag(R))
    Sig = (Q * tau) @ Q.T
    X = rng.normal(size=(N, p)) @ (Q * np.sqrt(tau)).T
    _, d, info = swnl.analytical_nl_weighted(X, w, return_eigs=True, return_info=True)
    u, lam = info["u"], info["lam"]
    dstar = np.einsum("ij,jk,ki->i", u.T, Sig, u)
    ratio_d = d / dstar
    istar = int(np.argmin(ratio_d))
    t0 = time.time()
    wpos = w[w > 1e-250 * w.max()]
    e, abr, res = branch_points(wpos, p, rel_floor=1e-30)   # floor checked: distances unchanged to 1e-12
    vals = np.unique(wpos)
    cpu_bp = time.time() - t0
    good = (res < 1e-8) & (e.imag > 0)
    abr = abr[good]
    ah = info["a"]
    dist = np.abs(ah[:, None] - abr[None, :]).min(axis=1) / np.abs(ah)
    return dict(ratio=ratio, rep=rep, p=p, neff=neff, fail=bool(ratio_d.min() < 0.1), minr=ratio_d.min(),
                i_min=istar, lam_ratio=lam[0] / lam[-1], n6=int((w > 1e-6 * w.max()).sum()),
                n_bp=int(good.sum()), r=vals.size, bp_res_max=float(res.max()), cpu_bp=cpu_bp,
                dist_min=dist.min(), dist_at_min=dist[istar], i_dist_min=int(np.argmin(dist)),
                n_jump=info["n_jump"], n_restart=info["n_restart"])


if __name__ == "__main__":
    jobs = [(r, k) for r in RATIOS for k in range(REPS)]
    out = f"../results/branch_diag_{TAG}.csv"
    log = None
    import os
    os.makedirs("../results", exist_ok=True)
    rows = []
    with Pool(10) as pool:
        for i, row in enumerate(pool.imap_unordered(one, jobs)):
            rows.append(row)
            if (i + 1) % 50 == 0:
                pd.DataFrame(rows).to_csv(out, index=False)
                print(i + 1, "of", len(jobs), flush=True)
    pd.DataFrame(rows).sort_values(["ratio", "rep"]).to_csv(out, index=False)
    print("done", out)
