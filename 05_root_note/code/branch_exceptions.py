"""Failures of WA-NL with a branch-point distance above 1% (branch_diag_mc.py): compare the selected root with the
true root (02_SWNL_implementation_MC/code/tests/truth.true_k2) at the ten smallest eigenvalues, and record the
relative error of the kernel estimate of a there. Usage: python branch_exceptions.py TAG [n=...]"""
import sys
import numpy as np, pandas as pd
TAG = sys.argv[1]
sys.argv = [sys.argv[0], TAG] + sys.argv[2:]
exec(open("branch_diag_mc.py").read().split('if __name__')[0])
sys.path.insert(0, "../../02_SWNL_implementation_MC/code/tests")
from truth import true_k2

d = pd.read_csv(f"../results/branch_diag_{TAG}.csv")
rows = []
for r in d[d.fail & (d.dist_min > 0.01)].itertuples():
    rng = np.random.default_rng([SEED, int(round(100 * r.ratio)), r.rep])
    w = weights(rng); p = int(round(r.ratio * swnl.kish_neff(w)))
    tau = np.r_[np.ones(int(0.2 * p)), 3 * np.ones(int(0.4 * p))]; tau = np.r_[tau, 10 * np.ones(p - tau.size)]
    Q, R = np.linalg.qr(rng.normal(size=(p, p))); Q = Q * np.sign(np.diag(R))
    X = rng.normal(size=(N, p)) @ (Q * np.sqrt(tau)).T
    _, dd, info = swnl.analytical_nl_weighted(X, w, return_eigs=True, return_info=True)
    lam = np.clip(info["lam"], 1e-300, None)
    k, e, m, a, res = true_k2(lam[:10], w, p, tau)
    err_X = np.abs(info["X"][:10] - k) / np.abs(k); err_a = np.abs(info["a"][:10] - a) / np.abs(a)
    rows.append(dict(ratio=r.ratio, rep=r.rep, p=p, dist_min=r.dist_min, n_wrong10=int((err_X > 0.5).sum()),
                     err_a_min_eig=err_a[0], err_a_med10=np.median(err_a), truth_resid=res.max()))
pd.DataFrame(rows).to_csv(f"../results/branch_exceptions_{TAG}.csv", index=False)
print(pd.DataFrame(rows).to_string())
