"""Independent referee, round 5 (CSDA 2): does the classification of a root as wrong survive continuation in
higher precision with a certificate of every step?

The root X of  f(X; a) = sum_k w_k / (X + p w_k a) - 1 = 0  is followed in 40-digit arithmetic (mpmath) along a
polygon in the a-plane. A step from (a_j, X_j) to a_t is accepted only if a Rouche argument shows that the disk
D = {|X - X_j| < r} contains exactly one root for every a on the segment [a_j, a_t], and that the new root lies in D:
  * with S2 = sum_k w_k / d_k^2, d_k = |X_j + p w_k a_j|, |f^(k)(X_j)/k!| <= S2 / d_min^(k-1) for k >= 2, so with
    q = |f'| / (2 S2 + |f'|) and r = q d_min the tail of the Taylor series is at most |f'| r / 2 on the circle |X - X_j| = r,
    and f(.; a_j) has exactly one root in D if |f(X_j)| < |f'| r / 2;
  * |f(X; a) - f(X; a_j)| <= |a - a_j| sum_k p w_k^2 / ((d_k - r - p w_k |a - a_j|) (d_k - r)) on that circle;
    if this is below |f'| r / 2 - |f(X_j)| for |a - a_j| = |a_t - a_j|, no root crosses the circle and no pole enters D
    along the segment (Rouche), so the root followed from X_j is the unique root in D at a_t.
The bounds are evaluated with a safety factor of 0.9. A step that cannot be certified is halved.

The polygon: the nodes at which the double-precision sweep (swnl._solve_X_sweep) evaluates the path (the lead points
and the sample eigenvalues), with midpoints inserted in x until, on every edge, the deviation of the curve a(x) from
the chord at the midpoint is below 10% of the distance of the chord from the nearest branch point, and the chord is no
longer than that distance (branch points: branch_points.py, weights above 1e-30 times the largest, as in
exact_path_check.py).

Cases
  exact  TAG n ratio rep : the exact transform (truth.true_k2, height 1e-4); certified roots at the eigenvalues are
                           compared with the double-precision sweep and with the reference root.
  kernel TAG n ratio rep i0 : the kernel estimate (as in WA-NL) and the exact transform, both from the start, and the
                           straight segments from a_hat_i to a_i at i0 and at the eigenvalues above it until one returns
                           to the reference root (a closure point): the closed polygon formed by the two paths and the
                           two segments then has a nontrivial monodromy if the segment at i0 does not return.
Usage: python precision_check.py [procs=6]       Output: ../results/precision_check_*.csv, precision_check.log"""
import sys, time, json
from multiprocessing import Pool
import numpy as np, pandas as pd
import mpmath as mp
sys.path[:0] = ["../../02_SWNL_implementation_MC/code", "../../02_SWNL_implementation_MC/code/tests"]
sys.path.append("../../01_novelty_data_replication/code")
import root_grid as RG
from truth import true_k2
from branch_points import branch_points
from swnl import (_solve_X_sweep, lead_points, kish_neff, outer_root, analytical_nl_weighted, kernel_a,
                  _kernel_a_scalar)
from homotopy_check import follow

mp.mp.dps = 40
RHO, RES = 0.25, "../results/"
CASES = [("exact", "main_kernel", 1260, 3.0, 20), ("exact", "main_kernel", 1260, 3.0, 28),
         ("exact", "n630_kernel", 630, 2.5, 88), ("exact", "n630_kernel", 630, 2.5, 73),
         ("exact", "n630_kernel", 630, 3.0, 13), ("kernel", "n630_kernel", 630, 1.9, 9, 54)]


def draw(n, ratio, rep):
    """The data of replication rep, drawn as root_grid.one (and homotopy_check, exact_path_check) draw them."""
    p = int(round(ratio * RHO * n))
    rng = np.random.default_rng([31, n, int(RHO * 100), int(ratio * 100), 1, 1, 1])
    tau = RG.spectrum("3pt", p)
    for r in range(rep + 1):
        Q, _ = np.linalg.qr(rng.standard_normal((p, p)))
        s = RG.ar1_state(n, 0.99, rng); w = RG.sw_weights_neff(s, s[-1], RHO)
        X = rng.standard_normal((n, p)) @ (Q * np.sqrt(tau)).T
    w = w / w.sum()
    return p, tau, w, X


class Eq:
    def __init__(self, w, p):
        w = w[w > 0]
        self.W = [mp.mpf(float(x)) for x in w]
        self.PW = [p * x for x in self.W]
        self.wd, self.pwd, self.pw2 = w, p * w, p * w * w

    def ev(self, X, a):
        f, fp, fa = mp.mpc(-1), mp.mpc(0), mp.mpc(0)
        d = np.empty(len(self.W))
        for k, (wk, pk) in enumerate(zip(self.W, self.PW)):
            y = X + pk * a
            inv = 1 / y
            t = wk * inv
            f += t
            t2 = t * inv
            fp -= t2
            fa -= pk * t2
            d[k] = float(abs(y))
        return f, fp, fa, d

    def newton(self, X, a, maxit=60):
        for _ in range(maxit):
            E = self.ev(X, a)
            if not mp.isfinite(E[0]):
                return X, E, False
            if abs(E[0]) < mp.mpf(10) ** (-(mp.mp.dps - 6)):
                return X, E, True
            X = X - E[0] / E[1]
        return X, E, False

    def certify(self, Xc, E, Xt, da):
        f, fp, fa, d = E
        S2 = float(np.sum(self.wd / d ** 2)); fpa = float(abs(fp)); fab = float(abs(f))
        q = fpa / (2 * S2 + fpa); r = q * d.min()
        if not float(abs(Xt - Xc)) < 0.9 * r or not fab < 0.45 * fpa * r:
            return False, r
        den = d - r - self.pwd * da
        if np.any(den <= 0):
            return False, r
        B = da * np.sum(self.pw2 / (den * (d - r)))
        return bool(B < 0.9 * (0.5 * fpa * r - fab)), r


def track(eq, A, X0, log=None, label=""):
    """Certified continuation along the polygon A[0], A[1], ... from the root near X0 at A[0].
    Returns roots at the nodes, minimum relative certified radius on each edge, number of steps, max residual."""
    a = mp.mpc(complex(A[0]))
    X, E, ok = eq.newton(mp.mpc(complex(X0)), a)
    assert ok, "start not converged"
    out = np.empty(len(A), complex); out[0] = complex(X)
    rmin = np.full(len(A), np.inf); steps, fmax, sens = 0, float(abs(E[0])), 0.0
    h = None
    t0 = time.time()
    for i in range(1, len(A)):
        a0, a1 = mp.mpc(complex(A[i - 1])), mp.mpc(complex(A[i]))
        L = float(abs(a1 - a0))
        s = 0.0
        hh = L if h is None else min(L, h)
        while s < 1.0:
            ds = min(1.0 - s, hh / L) if L > 0 else 1.0 - s
            at = a0 + (s + ds) * (a1 - a0)
            da = float(abs(at - a))
            Xp = X - E[2] / E[1] * (at - a)
            Xt, Et, ok = eq.newton(Xp, at)
            good, r = eq.certify(X, E, Xt, da) if ok else (False, 0.0)
            if good:
                rmin[i] = min(rmin[i], r / float(abs(X)))
                sens = max(sens, float(abs(E[2] / E[1]) * abs(a) / abs(X)))
                X, E, a, s = Xt, Et, at, s + ds
                fmax = max(fmax, float(abs(E[0])))
                steps += 1
                hh = 2 * da
            else:
                hh = da / 2
                if hh < 1e-30 * max(float(abs(a)), 1.0):
                    raise RuntimeError(f"{label}: step underflow at node {i}")
        out[i] = complex(X)
        h = hh
        if log and i % 200 == 0:
            log(f"{label}: node {i}/{len(A) - 1}, steps {steps}, {time.time() - t0:.0f}s")
    return out, rmin, steps, fmax, sens


def refine(x, A, afun, bp, tol=0.1, maxnodes=400000):
    """Insert midpoints in x until every edge is close to the curve and short relative to its distance from bp."""
    edges = [(x[i], A[i], x[i + 1], A[i + 1], False) for i in range(len(x) - 1)]
    for _ in range(60):
        todo = [k for k, e in enumerate(edges) if not e[4]]
        if not todo:
            break
        xm = np.array([0.5 * (edges[k][0] + edges[k][2]) for k in todo])
        am = afun(xm)
        Al = np.array([edges[k][1] for k in todo]); Ar = np.array([edges[k][3] for k in todo])
        de = seg_dist(Al, Ar, bp)
        need = (np.abs(am - 0.5 * (Al + Ar)) > tol * de) | (np.abs(Ar - Al) > de)
        new, j = [], 0
        for k, e in enumerate(edges):
            if e[4]:
                new.append(e); continue
            fin = not need[j]
            new += [(e[0], e[1], xm[j], am[j], fin), (xm[j], am[j], e[2], e[3], fin)]
            j += 1
        edges = new
        if len(edges) > maxnodes:
            raise RuntimeError("polygon too large")
    xs = np.r_[[e[0] for e in edges], edges[-1][2]]
    As = np.r_[[e[1] for e in edges], edges[-1][3]]
    de = seg_dist(As[:-1], As[1:], bp)
    return xs, As, float(np.min(de / np.abs(As[1:])))


def seg_dist(Al, Ar, P, chunk=1000):
    out = np.empty(len(Al))
    for s in range(0, len(Al), chunk):
        A, B = Al[s:s + chunk, None], Ar[s:s + chunk, None]
        D = B - A
        t = np.clip(np.real((P[None, :] - A) * np.conj(D)) / np.maximum(np.abs(D) ** 2, 1e-300), 0, 1)
        out[s:s + chunk] = np.abs(A + t * D - P[None, :]).min(1)
    return out


def path_nodes(kind, lam, w, p, tau):
    neff = kish_neff(w); h = neff ** (-1.0 / 3.0)
    if kind == "exact":
        xl = np.r_[lam[-1] * np.geomspace(30.0, 1.5, 12), lead_points(lam, h)]
        afun = lambda xx: true_k2(np.asarray(xx, float), w, p, tau)[3]
        A = afun(np.r_[xl, lam[::-1]])
    else:
        xl = lead_points(lam, h); hl = h * lam
        afun = lambda xx: np.array([_kernel_a_scalar(v, lam, hl) for v in np.atleast_1d(xx)])
        A = np.r_[kernel_a(lam, h, xl), 1.0 + lam[::-1] * kernel_a_m(lam, h)[::-1]]
    A = A.astype(complex); A[0] = A[0].real
    return np.r_[xl, lam[::-1]], A, afun, len(xl)


def kernel_a_m(lam, h):
    from swnl import _density_hilbert
    f, Hf = _density_hilbert(lam, h)
    return np.pi * (Hf + 1j * f)


def certified_path(kind, lam, w, p, tau, bp, eq, log, label):
    xs, A, afun, nl = path_nodes(kind, lam, w, p, tau)
    xr, Ar, dmin_rel = refine(xs, A, afun, bp)
    pos = np.searchsorted(-xr, -lam[::-1])                 # node index of each eigenvalue (descending x)
    assert np.allclose(xr[pos], lam[::-1], rtol=0, atol=0)
    X0 = outer_root(w, p, Ar[0].real)
    log(f"{label}: polygon {len(xr)} nodes (from {len(xs)}), min relative distance from a branch point {dmin_rel:.3g}")
    Xc, rmin, steps, fmax, sens = track(eq, Ar, X0, log, label)
    # minimum certified radius between consecutive eigenvalues (from the previous eigenvalue, or the start)
    rr = np.array([rmin[(pos[j - 1] + 1 if j else 1):pos[j] + 1].min() for j in range(len(pos))])
    return Xc[pos][::-1], rr[::-1], dict(nodes=len(xr), nodes0=len(xs), dmin_rel=dmin_rel, steps=steps, fmax=fmax,
                                         sens=sens, rad_min=float(rr.min()))


def run(case):
    kind, tag, n, ratio, rep = case[:5]
    label = f"{kind} {tag} r{ratio:g} rep{rep}"
    logf = open(RES + f"precision_check_{kind}_{tag}_r{ratio:g}_{rep}.log", "w")
    def log(s):
        logf.write(s + "\n"); logf.flush()
    t0 = time.time()
    p, tau, w, Xd = draw(n, ratio, rep)
    lam = np.clip(RG._eig_sorted(RG.weighted_cov(Xd, w, False))[0], 1e-300, None)
    k, e, m, a, res = true_k2(lam, w, p, tau)
    wp = w[w > 0]
    z, abp, bres = branch_points(wp, p, rel_floor=1e-30)
    g = (bres < 1e-8) & (z.imag > 0)
    bp = np.r_[abp[g], np.conj(abp[g])]
    eq = Eq(w, p)
    Xc, rr, info = certified_path("exact", lam, w, p, tau, bp, eq, log, label + " exact")
    rel = lambda u, v: np.abs(u - v) / np.abs(v)
    rows = pd.DataFrame(dict(i=np.arange(p), lam=lam, k=k, X_cert=Xc, rad=rr, cert_vs_ref=rel(Xc, k), truth_resid=res))
    summ = dict(kind=kind, tag=tag, ratio=ratio, rep=rep, p=p, truth_resid=float(res.max()),
                exact=info, exact_wrong_cert=float(np.mean(rel(Xc, k) > 0.01)))
    if kind == "exact":
        neff = kish_neff(w); h = neff ** (-1.0 / 3.0)
        xl = np.r_[lam[-1] * np.geomspace(30.0, 1.5, 12), lead_points(lam, h)]
        kl, el, ml, al, rl = true_k2(xl, w, p, tau)
        afun = lambda x_: true_k2(np.array([x_]), w, p, tau)[3][0]
        with np.errstate(all="ignore"):
            Xs = _solve_X_sweep(w, p, a, al, afun=afun, x=lam, x_lead=xl, max_root_step=0.02)[0]
        rows["X_double"] = Xs; rows["cert_vs_double"] = rel(Xc, Xs)
        summ.update(double_wrong=float(np.mean(rel(Xs, k) > 0.01)),
                    cert_eq_double=int(np.sum(rel(Xc, Xs) < 1e-6)),
                    cert_eq_ref=int(np.sum(rel(Xc, k) < 1e-6)))
    else:
        i0 = case[5]
        with np.errstate(all="ignore"):
            _, d, kin = analytical_nl_weighted(Xd, w, False, True, True)
        ah, Xh = kin["a"], kin["X"]
        Kc, kr, kinfo = certified_path("kernel", lam, w, p, tau, bp, eq, log, label + " kernel")
        rows["a_hat"], rows["X_hat_double"], rows["X_hat_cert"], rows["rad_kernel"] = ah, Xh, Kc, kr
        rows["kernel_cert_vs_double"] = rel(Kc, Xh)
        summ.update(kernel=kinfo, kernel_disc_double=int(np.sum(rel(Xh, k) > 0.5)),
                    kernel_cert_eq_double=int(np.sum(rel(Kc, Xh) < 1e-6)), segments=[])
        i = i0
        while True:
            xd = follow(w, p, ah[i], Xh[i], a[i])[0]
            Ys, sr, sst, sfm, ssn = track(eq, np.array([ah[i], a[i]]), Kc[i], None, f"segment {i}")
            seg = dict(i=int(i), end_cert=str(Ys[-1]), end_double=str(xd), cert_vs_ref=float(rel(Ys[-1], k[i])),
                       double_vs_ref=float(rel(xd, k[i])), cert_vs_double=float(abs(Ys[-1] - xd) / abs(xd)),
                       steps=sst, rad_min=float(sr[1]), fmax=sfm, dist=float(abs(ah[i] - a[i]) / abs(a[i])))
            summ["segments"].append(seg)
            log(json.dumps(seg))
            if i != i0 and seg["cert_vs_ref"] < 1e-6:
                break
            i += 1
            if i >= p or i > i0 + 40:
                break
    rows.to_csv(RES + f"precision_check_{kind}_{tag}_r{ratio:g}_{rep}.csv", index=False)
    summ["cpu"] = time.time() - t0
    log("SUMMARY " + json.dumps(summ))
    logf.close()
    return summ


if __name__ == "__main__":
    o = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
    cases = CASES if "only" not in o else [CASES[int(j)] for j in o["only"].split(",")]
    with Pool(int(o.get("procs", 6))) as pool:
        for s in pool.imap_unordered(run, cases):
            print(json.dumps(s), flush=True)
            with open(RES + "precision_check_summary.jsonl", "a") as fh:
                fh.write(json.dumps(s) + "\n")
