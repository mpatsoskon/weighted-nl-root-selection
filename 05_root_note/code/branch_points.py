"""Branch points of the weighted relation (eq:X), which depend on the weights only.

In e = a/X the relation reads F(e) = sum_k w_k e / (1 + p w_k e) = a. Multiple roots are the zeros of
F'(e) = sum_k w_k / (1 + p w_k e)^2: 2r - 2 of them, in r - 1 conjugate pairs (r = number of distinct positive
weights). They are found simultaneously by the Aberth-Ehrlich iteration applied to the polynomial
h(e) = F'(e) prod_k (1 + p w_k e)^2 (Newton ratio h/h' = 1 / (F''/F' + sum_k 2 p w_k / (1 + p w_k e))), iterating
the r - 1 roots in the upper half-plane with their conjugates included in the repulsion term.
The branch points in the a-plane are a_j = F(e_j)."""
import numpy as np


def branch_points(w, p, iters=3000, tol=1e-13, rel_floor=1e-250):
    """Return (e, a, res): zeros of F' in the upper half-plane, branch points a = F(e), and the relative
    residual |F'(e)| / sum_k |w_k / (1 + p w_k e)^2| of each. Weights below rel_floor * max(w) are dropped;
    equal weights are merged into one pole."""
    w = np.asarray(w, float)
    w = w[w > rel_floor * w.max()]
    vals, cnt = np.unique(w, return_counts=True)
    wv, wp = vals * cnt, vals
    poles = np.sort(-1.0 / (p * wp))
    mid = -np.sqrt(poles[:-1] * poles[1:])
    wid = poles[1:] - poles[:-1]
    z = mid + 0.3j * wid                                 # r - 1 starts in the upper half-plane
    done = np.zeros(z.size, bool)
    for _ in range(iters):
        t = 1.0 + p * np.outer(z, wp)
        with np.errstate(all="ignore"):
            f1 = (wv / t**2).sum(1)
            f2 = (-2.0 * p * wv * wp / t**3).sum(1)
            N = 1.0 / (f2 / f1 + (2.0 * p * wp / t).sum(1))
            D = z[:, None] - z[None, :]
            np.fill_diagonal(D, np.inf)
            S = (1.0 / D).sum(1) + (1.0 / (z[:, None] - np.conj(z)[None, :])).sum(1)
            step = N / (1.0 - N * S)
        fin = np.isfinite(step)
        step = np.where(fin & ~done, step, 0.0)
        z = z - step
        z = np.where(z.imag < 0, np.conj(z), z)          # keep every iterate in the upper half-plane
        done |= fin & (np.abs(step) <= tol * np.abs(z))
        if done.all():
            break
    t = 1.0 + p * np.outer(z, wp)
    with np.errstate(all="ignore"):
        res = np.abs((wv / t**2).sum(1)) / np.abs(wv / t**2).sum(1)
    a = (wv * z[:, None] / t).sum(1)
    return z, a, res


if __name__ == "__main__":                              # check against roots computed in 80-digit arithmetic
    import mpmath as mp
    mp.mp.dps = 80

    def exact(w, p):
        r = len(w); W = [mp.mpf(float(x)) for x in w]
        def pmul(a, b):
            c = [mp.mpf(0)] * (len(a) + len(b) - 1)
            for i, x in enumerate(a):
                for j, y in enumerate(b):
                    c[i + j] += x * y
            return c
        tot = [mp.mpf(0)] * (2 * r - 1)
        for k in range(r):
            t = [W[k]]
            for j in range(r):
                if j != k:
                    t = pmul(t, pmul([1, p * W[j]], [1, p * W[j]]))
            for i, x in enumerate(t):
                tot[i] += x
        rts = mp.polyroots(list(reversed(tot)), maxsteps=2000, extraprec=2000)
        return np.array([complex(x) for x in rts if mp.im(x) > 0])

    rng = np.random.default_rng(1); bad = 0; worst = 0.0
    for trial in range(300):
        r = int(rng.integers(3, 12)); p = int(rng.integers(1, 20))
        w = rng.exponential(size=r) ** int(rng.integers(1, 6)); w /= w.sum()
        e, a, res = branch_points(w, p)
        ex = exact(w, p)
        d = max(np.min(np.abs(ex - x)) / np.abs(x) for x in e)
        hit = {int(np.argmin(np.abs(ex - x))) for x in e}
        if len(e) != r - 1 or (e.imag <= 0).any() or len(hit) != r - 1 or d > 1e-8:
            bad += 1
        else:
            worst = max(worst, d)
    print(f"300 problems: {bad} failures; worst relative distance to the 80-digit roots {worst:.1e}")
