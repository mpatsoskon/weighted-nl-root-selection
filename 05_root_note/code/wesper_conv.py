"""WA-NL, CV and the Kish formula against WeSpeR (Oriol 2024, arXiv 2410.14413) run to convergence.

Baseline design of Section 5 / Appendix B: n = 1260, rho = 0.25, population eigenvalues 1, 3, 10 (20/40/40 %),
Haar eigenvectors, Gaussian data; state-kernel weights on an independent AR(1) state, or exponential weights.
WeSpeR settings follow the author's experiments (WeSpeR_MD, root method, Adam, lr 5e-2, omega = min(400, p)),
with n_epochs = EPOCHS (default 400; the earlier comparison used 50). Kernel weights enter WeSpeR through their
empirical distribution binned into ND equal-probability atoms; exponential weights through its exact 'ewma' law.
Runs in the separate environment ~/.venvs/wesper (Python 3.12, torch, scikit-learn).
Usage: python wesper_conv.py TAG [reps=10] [epochs=400] [ratios=0.5,1] [w=kernel,ewma] [ND=100]"""
import sys, time, types
import numpy as np, pandas as pd
from multiprocessing import Pool

sys.path.insert(0, "../../02_SWNL_implementation_MC/code")
sys.path.insert(0, "../../02_SWNL_implementation_MC/external/WeSpeR/code")
_stub = types.ModuleType("covest.dcc_nl")              # DCC is not used here
_stub.dcc_forecast_Q = _stub.fit_dcc_composite = _stub.fit_garch11 = None
sys.modules["covest.dcc_nl"] = _stub
import swnl

ARGS = dict(a.split("=") for a in sys.argv[2:])
TAG = sys.argv[1]
REPS, EPOCHS, ND = int(ARGS.get("reps", 10)), int(ARGS.get("epochs", 400)), int(ARGS.get("ND", 100))
RATIOS = [float(x) for x in ARGS.get("ratios", "0.5,1").split(",")]
WKINDS = ARGS.get("w", "kernel,ewma").split(",")
N, RHO, SEED = 1260, 0.25, 20261221


def wesper(X, w, kind, hl, epochs, lr=5e-2):
    import torch
    from WeSpeR_MD import WeSpeR_MD
    from weighted_LWO_estimator import wLWO_estimator
    torch.set_num_threads(1)
    n, p = X.shape
    W = n * w
    S = X.T @ (W[:, None] * X) / n
    lam, U = np.linalg.eigh(S)
    if kind == "ewma":
        weights, w_args = "ewma", [n * np.log(2) / hl, 30]
        d, wd = torch.ones(1), torch.ones(1)
    else:
        q = np.sort(W)
        d = torch.tensor([b.mean() for b in np.array_split(q, ND)])
        wd = torch.ones(ND) / ND
        d = d / (d * wd).sum()
        weights, w_args = "Ndiracs", [1, 30]
    e = np.linalg.eigvalsh(wLWO_estimator(X, W / n, assume_centered=True, S_r=None, est=False))
    tau0 = np.sort(np.unique(np.around(e, 12)))
    tau0 = torch.tensor(np.sort(np.random.default_rng(0).choice(tau0 / tau0.mean() * e.mean(), p)))
    est = WeSpeR_MD(bias=True, assume_centered=True).fit_from_F(
        torch.tensor(lam), U, torch.tensor(W), tau_init=tau0, wt=None, d=d, wd=wd, c=p / n, mu=0.1,
        weights=weights, w_args=w_args, omega=min(400, p), lr=lr, n_epochs=epochs, loss_type="trap",
        method="root", verbose=False)
    Sig = est.get_covariance(d=d, wd=wd, weights=weights, w_args=w_args, method="root", verbose=False)
    loss = np.asarray([float(x) for x in np.ravel(est.loss)]) if est.loss is not None else np.array([np.nan])
    return np.asarray(Sig), loss


def one(job):
    kind, ratio, rep = job
    rng = np.random.default_rng([SEED, {"kernel": 1, "ewma": 2}[kind], int(round(100 * ratio)), rep])
    hl = swnl.half_life_for_neff(N, RHO)
    if kind == "ewma":
        w = swnl.ewma_weights(N, hl)
    else:
        s = np.zeros(N + 200); eps = rng.normal(size=N + 200)
        for k in range(1, N + 200):
            s[k] = 0.99 * s[k - 1] + eps[k]
        s = s[200:]
        w = swnl.sw_weights_neff(s, s[-1], RHO)
    neff = swnl.kish_neff(w)
    p = int(round(ratio * RHO * N))
    tau = np.r_[np.ones(int(0.2 * p)), 3 * np.ones(int(0.4 * p))]
    tau = np.r_[tau, 10 * np.ones(p - tau.size)]
    Q, R = np.linalg.qr(rng.normal(size=(p, p)))
    Q = Q * np.sign(np.diag(R))
    Sig = (Q * tau) @ Q.T
    X = rng.normal(size=(N, p)) @ (Q * np.sqrt(tau)).T
    Sw = swnl.weighted_cov(X, w, False)
    lam, u = np.linalg.eigh(Sw)
    dor = np.einsum("ij,jk,ki->i", u.T, Sig, u)
    Sor = (u * dor) @ u.T
    fr = lambda A: np.linalg.norm(A - Sig) ** 2
    base = fr(Sw) - fr(Sor)
    g0 = 1.0 / np.linalg.solve(Sig, np.ones(p)).sum()
    def gmv(S):
        x = np.linalg.solve(S, np.ones(p)); x /= x.sum()
        return float(x @ Sig @ x / g0)
    row = dict(kind=kind, ratio=ratio, rep=rep, p=p, neff=neff, gmv_OR=gmv(Sor))
    est = {}
    t0 = time.perf_counter(); est["WA"] = swnl.analytical_nl_weighted(X, w, False); row["cpu_WA"] = time.perf_counter() - t0
    t0 = time.perf_counter(); est["CV"] = swnl.cv_nl_weighted(X, w, K=5, demean=False); row["cpu_CV"] = time.perf_counter() - t0
    est["Kish"] = swnl.swnl_kish(X, w, False, extend=True)
    t0 = time.perf_counter()
    try:                                     # WeSpeR can stop with an exception (seen at p = 1.9 n_eff): record it
        est["WS"], loss = wesper(X, w, kind, hl, EPOCHS); row["ws_error"] = ""
    except Exception as ex:
        loss = np.array([np.nan]); row["ws_error"] = f"{type(ex).__name__}: {ex}"
    row["cpu_WS"] = time.perf_counter() - t0
    for k, S in est.items():
        dk = np.einsum("ij,jk,ki->i", u.T, S, u)
        row[f"prial_{k}"] = (fr(Sw) - fr(S)) / base
        row[f"gmv_{k}"] = gmv(S)
        row[f"minr_{k}"] = float(np.min(dk / dor))
    L = len(loss)
    marks = (0.125, 0.25, 0.5, 0.75, 1.0) if EPOCHS <= 400 else [k / EPOCHS for k in range(100, EPOCHS + 1, 100)]
    for frac in marks:                       # runs above 400 epochs (referee round 2): the loss every 100 epochs
        row[f"loss_{int(round(frac * EPOCHS))}"] = float(loss[max(0, int(round(frac * L)) - 1)]) if L > 1 else np.nan
    return row


if __name__ == "__main__":
    jobs = [(k, r, i) for k in WKINDS for r in RATIOS for i in range(REPS)]
    out = f"../results/wesper_conv_{TAG}.csv"
    rows = []
    import os
    if os.path.exists(out):                  # resume: keep finished jobs
        old = pd.read_csv(out)
        rows = old.to_dict("records")
        done = set(zip(old.kind, old.ratio, old.rep))
        jobs = [j for j in jobs if j not in done]
        print("resuming;", len(rows), "done,", len(jobs), "to run", flush=True)
    with Pool(10) as pool:
        for i, row in enumerate(pool.imap_unordered(one, jobs)):
            rows.append(row)
            pd.DataFrame(rows).to_csv(out, index=False)
            print(i + 1, "of", len(jobs), row["kind"], row["ratio"], row["rep"], f"WS {row['cpu_WS']:.0f}s", row.get("ws_error", ""), flush=True)
    print("done", out)
