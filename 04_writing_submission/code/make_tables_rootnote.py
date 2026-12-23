"""Tables and text numbers of "Root Selection for Analytical Nonlinear Shrinkage of Weighted Sample
Covariance Matrices", rebuilt from the per-replication result files in this repository.

Run (from this folder):  python make_tables_rootnote.py
Writes ../paper/tables/*.tex and ../paper/tables/numbers_rootnote.txt; the result files are only read. Every
number in the tables, and every simulation number in the text that is not in a table, comes from here.
Extracted from the authors' table script, which also builds the tables of the companion paper; the functions
are unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MC = ROOT / "02_SWNL_implementation_MC" / "results"
RN = ROOT / "05_root_note" / "results"
OUT = Path(__file__).resolve().parents[1] / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "02_SWNL_implementation_MC" / "code"))
sys.path.insert(0, str(ROOT / "02_SWNL_implementation_MC" / "code" / "tests"))
NOTES = []
_GRID = {}

def note(s):
    NOTES.append(s)
    print(s)

def f2(x, bold=False, nd=2):
    if pd.isna(x):
        return "--"
    s = f"{x:.{nd}f}"
    return f"\\textbf{{{s}}}" if bold else s

def save(name, body):
    (OUT / f"{name}.tex").write_text(body, encoding="utf-8")
    print("wrote", name)

def grid(tag):
    """(summary, raw) of a design-grid run, rebuilt from the raw file (see root_grid.load_raw)."""
    if tag not in _GRID:
        import root_grid                          # summary rebuilt from the raw file in memory; no file is written
        df = root_grid.load_raw(root_grid.RESULTS / f"root_grid_{tag}_raw.csv")
        rows = [root_grid.summarise(g, ratio, int(g.p.iloc[0]), len(g)) for ratio, g in df.groupby("ratio", sort=False)]
        _GRID[tag] = (pd.DataFrame(rows), df)
    return _GRID[tag]


def _auc(score, y):
    """Area under the ROC curve of score for the event y (Mann-Whitney), nan if only one class."""
    y = np.asarray(y, bool); s = np.asarray(score, float)
    if y.all() or (~y).all():
        return np.nan
    from scipy.stats import mannwhitneyu
    return mannwhitneyu(s[y], s[~y]).statistic / (y.sum() * (~y).sum())


def table_accuracy():
    lines = [r"\begin{tabular}{rrcccccccccc}", r"\toprule",
             r" & & \multicolumn{3}{c}{PRIAL} & \multicolumn{4}{c}{GMV loss} & WA-NL & \multicolumn{2}{c}{CPU (s)} \\",
             r"\cmidrule(lr){3-5} \cmidrule(lr){6-9} \cmidrule(lr){10-10} \cmidrule(lr){11-12}",
             r"$p/\neff$ & $p$ & WA-NL & Kish & CV & WA-NL & Kish & CV & Oracle & Fail \% & WA-NL & CV \\", r"\midrule"]
    for tag, lab in [("main_kernel", "State-kernel weights"), ("main_ewma", "Exponential weights")]:
        f = MC / f"root_grid_{tag}.csv"
        if not f.exists():
            continue
        t, raw = grid(tag)
        lines.append(rf"\multicolumn{{12}}{{l}}{{\emph{{{lab}}}}} \\")
        for _, x in t.iterrows():
            g = lambda k: f"{x[k]:.3f}" if x[k] < 100 else f"{x[k]:,.0f}".replace(",", "{,}")
            lines.append(" & ".join([f"{x['ratio']:g}", f"{int(x['p'])}", f"{x['prial_WA']:.3f}", f"{x['prial_KishX']:.3f}",
                                     f"{x['prial_CV']:.3f}", g("gmv_WA"), g("gmv_KishX"), g("gmv_CV"), g("gmv_OR"),
                                     f"{100 * (raw[raw.ratio == x['ratio']].minr_WA < 0.1).mean():.1f}", f"{x['cpu_WA']:.2f}", f"{x['cpu_CV']:.2f}"]) + r" \\")
            rr = raw[raw.ratio == x["ratio"]]
            note(f"accuracy tails {tag} ratio {x['ratio']:g}: GMV loss mean / median / 95th percentile / max: " + "; ".join(
                f"{k} {rr[c].mean():.3f} / {rr[c].median():.3f} / {rr[c].quantile(.95):.3f} / {rr[c].max():.3f}" for k, c in (("WA", "gmv_WA"), ("Kish", "gmv_KishX"), ("CV", "gmv_CV"))))
            note(f"accuracy {tag} ratio {x['ratio']:g}: min d/d* WA {x['minr_WA']:.2g}, CV {x['minr_CV']:.2g}; fail share (min<0.1) WA {(rr.minr_WA < 0.1).mean():.3f} CV {(rr.minr_CV < 0.1).mean():.3f}; "
                 f"median GMV WA {rr.gmv_WA.median():.3f} CV {rr.gmv_CV.median():.3f}; GMV WA on non-fail reps {rr.gmv_WA[rr.minr_WA >= 0.1].mean():.3f} vs CV {rr.gmv_CV[rr.minr_WA >= 0.1].mean():.3f}")
            note(f"accuracy {tag} ratio {x['ratio']:g}: reps {int(x['reps'])}; PRIAL se WA {x['prial_WA_se']:.4f} CV {x['prial_CV_se']:.4f}; "
                 f"GMV WA-CV {x['dgmv_WA_CV']:+.4f} ({x['dgmv_WA_CV_se']:.4f}); GMV WA-KishX {x['dgmv_WA_KishX']:+.3f} ({x['dgmv_WA_KishX_se']:.3f}); "
                 f"PRIAL WA-CV {x['dprial_WA_CV']:+.4f} ({x['dprial_WA_CV_se']:.4f}); restarts {x['restart_WA']:.3f} fallbacks {x['fallback_WA']:.3f} "
                 f"path {x['path_WA']:.0f}; lam_min {x['lam_min']:.1e}; min #w>1e-6wmax {x['n_w6']:.0f}")
        lines.append(r"\midrule" if tag == "main_kernel" else r"\bottomrule")
    lines.append(r"\end{tabular}")
    save("accuracy", "\n".join(lines))


def table_designs():
    pc = lambda v: "--" if pd.isna(v) else f"{100 * v:.1f}"
    des = [("rho10_kernel", "$\\rho=0.10$"), ("rho15_kernel", "$\\rho=0.15$"), ("rho50_kernel", "$\\rho=0.50$"),
           ("cont_kernel", "Continuous spectrum"), ("t5_kernel", "$t_5$ innovations"), ("n630_kernel", "$n=630$"),
           ("n630_ewma", "$n=630$, exponential")]
    des = [(t, l) for t, l in des if (MC / f"root_grid_{t}.csv").exists()]
    lines = [r"\begin{tabular}{lrrcccccccc}", r"\toprule",
             r" & & & Wrong & Discrep. & \multicolumn{3}{c}{PRIAL} & \multicolumn{2}{c}{GMV loss} & \\",
             r"\cmidrule(lr){6-8} \cmidrule(lr){9-10}",
             r"Design & $p/\neff$ & $p$ & root \%, exact & $>$50\%, kernel & WA-NL & Kish & CV & WA-NL & CV & Fail \% \\", r"\midrule"]
    for i, (tag, lab) in enumerate(des):
        t, raw = grid(tag)
        for j, (_, x) in enumerate(t.iterrows()):
            rr = raw[raw.ratio == x["ratio"]]
            ex = rr[rr.truth_resid <= 1e-6]                # same reference-quality rule as Table 2 (independent referee, round 4)
            note(f"designs {tag} ratio {x['ratio']:g}: exact references attempted {int(rr.truth_resid.notna().sum())}, retained (resid <= 1e-6) {len(ex)}; "
                 f"GMV loss WA mean / median / 95th percentile / max {rr.gmv_WA.mean():.3f} / {rr.gmv_WA.median():.3f} / {rr.gmv_WA.quantile(.95):.3f} / {rr.gmv_WA.max():.3f}")
            lines.append(" & ".join([lab if j == 0 else "", f"{x['ratio']:g}", f"{int(x['p'])}", pc(ex.wrong_exact_sweep.mean() if len(ex) else np.nan),
                                     pc(ex.wrong_kernel_sweep.mean() if len(ex) else np.nan), f"{x['prial_WA']:.3f}", f"{x['prial_KishX']:.3f}", f"{x['prial_CV']:.3f}",
                                     (f"{x['gmv_WA']:.3f}" if x['gmv_WA'] < 100 else f"{x['gmv_WA']:,.0f}".replace(",", "{,}")), f"{x['gmv_CV']:.3f}",
                                     f"{100 * (raw[raw.ratio == x['ratio']].minr_WA < 0.1).mean():.1f}"]) + r" \\")
            note(f"designs {tag} ratio {x['ratio']:g}: min d/d* WA {x['minr_WA']:.2g}")
            note(f"designs {tag} ratio {x['ratio']:g}: reps {int(x['reps'])} exact {int(x['exact_reps'])}; GMV WA-CV {x['dgmv_WA_CV']:+.4f} ({x['dgmv_WA_CV_se']:.4f}); "
                 f"GMV KishX {x['gmv_KishX']:.3f}; lam_min {x['lam_min']:.1e}; min #w>1e-6 {x['n_w6']:.0f}")
        lines.append(r"\midrule" if i < len(des) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    save("designs", "\n".join(lines))


def table_failmap():
    des = [("main_kernel", "Gaussian kernel, $n=1260$, $\\rho=0.25$"), ("n630_kernel", "Gaussian kernel, $n=630$, $\\rho=0.25$"),
           ("rho10_kernel", "Gaussian kernel, $n=1260$, $\\rho=0.10$"), ("rho50_kernel", "Gaussian kernel, $n=1260$, $\\rho=0.50$"),
           ("main_epan", "Epanechnikov kernel, $n=1260$, $\\rho=0.25$"), ("main_ewma", "Exponential, $n=1260$, $\\rho=0.25$")]
    des = [(t, l) for t, l in des if (MC / f"fail_map_{t}.csv").exists()]
    D = {}
    for tag, _ in des:
        d = pd.read_csv(MC / f"fail_map_{tag}.csv")
        d["defined"] = d["minr_WA"].notna() if "minr_WA" in d else False
        d["fail"] = d["minr_WA"] < 0.1 if "minr_WA" in d else False
        d["q6"], d["q3"] = d.p / d.n_w6, d.p / d.n_w3
        D[tag] = d
        f = MC / f"root_grid_{tag}_raw.csv"
        if f.exists() and "minr_WA" in d:          # same draws as the design grid: check
            g = pd.read_csv(f)[["ratio", "rep", "minr_WA"]].merge(d[["ratio", "rep", "minr_WA"]], on=["ratio", "rep"], suffixes=("_grid", "_map"))
            ok = g.minr_WA_grid >= 0.1
            note(f"failmap {tag}: {len(g)} replications in common with root_grid; failure flag agrees in {int(((g.minr_WA_map < 0.1) == ~ok).sum())}; "
                 f"max relative difference of min d/d* on replications without failure {(g.minr_WA_map / g.minr_WA_grid - 1)[ok].abs().max():.1e}")
    # Panel A: by design and p / n_eff
    lines = [r"\begin{tabular}{lrrcccccc}", r"\toprule",
             r"Weights & $p/\neff$ & $p$ & $n_{6}$ (median) & $p/n_{6}$ & Defined \% & Fail \% & Jumps & Restarts \\", r"\midrule"]
    for i, (tag, lab) in enumerate(des):
        d = D[tag]
        for j, (ratio, x) in enumerate(d.groupby("ratio")):
            y = x[x.defined]
            cells = [lab if j == 0 else "", f"{ratio:g}", f"{int(x.p.iloc[0])}", f"{x.n_w6.median():.0f}", f"{x.q6.median():.2f}", (f"{100 * x.defined.mean():.1f}" if 0 < x.defined.mean() < 0.01 else f"{100 * x.defined.mean():.0f}")]
            cells += ["--", "--", "--"] if y.empty else [f"{100 * y.fail.mean():.1f}", f"{int((y.n_jump > 0).sum())}", f"{int(y.n_restart.sum())}"]
            lines.append(" & ".join(cells) + r" \\")
            if not y.empty:
                note(f"failmap {tag} ratio {ratio:g}: p {int(x.p.iloc[0])}, defined {int(x.defined.sum())}/{len(x)}, n_w6 {x.n_w6.min()}-{x.n_w6.max()} median {x.n_w6.median():.0f}, "
                     f"n_w3 median {x.n_w3.median():.0f}, n_pos min {x.n_pos.min()}; fail {int(y.fail.sum())} ({100 * y.fail.mean():.1f}%); reps with accepted jump {int((y.n_jump > 0).sum())} "
                     f"(of which failures {int(((y.n_jump > 0) & y.fail).sum())}), jumps {int(y.n_jump.sum())}, max jump {y.max_jump.max():.3g}; restarts {int(y.n_restart.sum())}; "
                     f"fail share by tercile of n_w6 (low to high) " + ("/".join(f"{100 * v:.0f}" for v in y.groupby(pd.qcut(y.n_w6.rank(method='first'), 3)).fail.mean()) if len(y) >= 3 else "n/a")
                     + (f"; among failures: share of eigenvalues below 0.1 d* median {(y[y.fail].n_bad / y[y.fail].p).median():.2f}, all at the lower end in "
                        f"{int((y[y.fail].first_bad == y[y.fail].n_bad - 1).sum())}/{int(y.fail.sum())}" if y.fail.any() else ""))
        lines.append(r"\midrule" if i < len(des) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    save("failmap", "\n".join(lines))
    # Panel B: pooled over the Gaussian-kernel designs, by p / n_6
    ker = [t for t, _ in des if t.endswith("_kernel")]
    edges = [0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, np.inf]
    labs = ["$\\le0.3$"] + [f"{a:g}--{b:g}" for a, b in zip(edges[1:-2], edges[2:-1])] + ["$>1$"]
    lines = [r"\begin{tabular}{l" + "c" * len(labs) + "}", r"\toprule", "$p/n_6$ & " + " & ".join(labs) + r" \\", r"\midrule"]
    for tag, lab in des:
        if tag not in ker and tag != "main_epan":
            continue
        y = D[tag][D[tag].defined]
        g = y.groupby(pd.cut(y.q6, edges), observed=False).fail.agg(["mean", "size"])
        lines.append(lab + " & " + " & ".join("--" if r["size"] == 0 else f"{100 * r['mean']:.0f} ({int(r['size'])})" for _, r in g.iterrows()) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    save("failmap_bins", "\n".join(lines))
    pool = pd.concat([D[t][D[t].defined].assign(design=t) for t in ker])
    if len(pool):
        note(f"failmap pooled Gaussian-kernel designs ({', '.join(ker)}): {len(pool)} replications, {int(pool.fail.sum())} failures; AUC of p/n_eff {_auc(pool.ratio, pool.fail):.3f}, "
             f"p/n_w6 {_auc(pool.q6, pool.fail):.3f}, p/n_w3 {_auc(pool.q3, pool.fail):.3f}, -log lam_min {_auc(-np.log(pool.lam_min.clip(lower=1e-300)), pool.fail):.3f}; "
             f"accepted jumps in {int((pool.n_jump > 0).sum())} replications; restarts {int(pool.n_restart.sum())}")
        for thr in (0.4, 0.5, 0.6):
            lo = pool[pool.q6 <= thr]
            note(f"failmap pooled: p/n_w6 <= {thr}: {int(lo.fail.sum())} failures in {len(lo)} replications; by design " +
                 ", ".join(f"{t} {int(v.fail.sum())}/{len(v)}" for t, v in lo.groupby("design")))
        for thr in (1.0, 1.2, 1.3, 1.5):
            lo = pool[pool.ratio <= thr]
            note(f"failmap pooled: p/n_eff <= {thr}: {int(lo.fail.sum())} failures in {len(lo)} replications; by design " +
                 ", ".join(f"{t} {int(v.fail.sum())}/{len(v)}" for t, v in lo.groupby("design")))
        for t in ker:
            y = pool[pool.design == t]
            note(f"failmap {t}: AUC p/n_eff {_auc(y.ratio, y.fail):.3f}, p/n_w6 {_auc(y.q6, y.fail):.3f}, p/n_w3 {_auc(y.q3, y.fail):.3f}")


def table_lammin():
    des = [("main_kernel", "Gaussian kernel, $n=1260$, $\\rho=0.25$"), ("n630_kernel", "Gaussian kernel, $n=630$, $\\rho=0.25$"),
           ("rho10_kernel", "Gaussian kernel, $n=1260$, $\\rho=0.10$"), ("rho50_kernel", "Gaussian kernel, $n=1260$, $\\rho=0.50$"),
           ("main_epan", "Epanechnikov kernel, $n=1260$, $\\rho=0.25$"), ("main_ewma", "Exponential, $n=1260$, $\\rho=0.25$")]
    des = [(t, l) for t, l in des if (MC / f"fail_map_{t}.csv").exists()]
    edges = [-np.inf, -6, -5, -4, -3, -2, np.inf]
    labs = ["$\\le-6$", "$-6$ to $-5$", "$-5$ to $-4$", "$-4$ to $-3$", "$-3$ to $-2$", "$>-2$"]
    lines = [r"\begin{tabular}{l" + "c" * len(labs) + "}", r"\toprule", r"$\log_{10}\lambda_{1}(S_w)$ & " + " & ".join(labs) + r" \\", r"\midrule"]
    pool = []
    for tag, lab in des:
        d = pd.read_csv(MC / f"fail_map_{tag}.csv")
        d = d[d.minr_WA.notna()].assign(fail=lambda x: x.minr_WA < 0.1, ll=lambda x: np.log10(x.lam_min.clip(lower=1e-300)), design=tag)
        pool.append(d)
        g = d.groupby(pd.cut(d.ll, edges), observed=False).fail.agg(["mean", "size"])
        lines.append(lab + " & " + " & ".join("--" if r["size"] == 0 else f"{100 * r['mean']:.0f} ({int(r['size'])})" for _, r in g.iterrows()) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    save("lammin", "\n".join(lines))
    pool = pd.concat(pool)
    for thr in (-2, -3, -4):
        hi = pool[pool.ll > thr]
        note(f"lammin simulation: lam_min > 1e{thr}: {int(hi.fail.sum())} failures in {len(hi)} replications ({100 * hi.fail.mean():.2f}%); by design "
             + ", ".join(f"{t} {int(v.fail.sum())}/{len(v)}" for t, v in hi.groupby("design")) + f"; share of all failures caught by lam_min <= 1e{thr}: "
             f"{100 * (pool.fail & (pool.ll <= thr)).sum() / pool.fail.sum():.1f}%; share of non-failures discarded {100 * (~pool.fail & (pool.ll <= thr)).sum() / (~pool.fail).sum():.1f}%")
    note(f"lammin simulation, all six designs pooled ({len(pool)} replications): AUC -log lam_min {_auc(-pool.ll, pool.fail):.3f}, p/n_eff {_auc(pool.ratio, pool.fail):.3f}, "
         f"p/n_w6 {_auc(pool.p / pool.n_w6, pool.fail):.3f}")
    # (the notes on return data that follow here in the authors' script belong to the companion paper)


def table_branch():
    """Distance of the branch points from the kernel path, and failures of WA-NL (branch_diag_mc.py)."""
    designs = [("kernel1260", "State-kernel weights, $n=1260$"), ("kernel630", "State-kernel weights, $n=630$"),
               ("ewma1260", "Exponential weights, $n=1260$")]
    L = [r"\begin{tabular}{rrrcccrccc}", r"\toprule",
         r" & & & \multicolumn{3}{c}{$\delta$ (\%): quantiles} & Fail with & \multicolumn{3}{c}{AUC for failure} \\",
         r"\cmidrule(lr){4-6} \cmidrule(lr){8-10}",
         r"$p/\neff$ & $p$ & Fail \% & 5\% & 50\% & 95\% & $\delta>1\%$ & $-\log\delta$ & $-\log\lambda_1$ & $p/n_6$ \\", r"\midrule"]
    pooled = []
    for i, (tag, lab) in enumerate(designs):
        f = RN / f"branch_diag_{tag}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        pooled.append(d.assign(design=tag))
        L.append(rf"\multicolumn{{10}}{{l}}{{\emph{{{lab}}}}} \\")
        for r, x in d.groupby("ratio"):
            q = 100 * x.dist_min.quantile([0.05, 0.5, 0.95]).values
            safe = x.dist_min > 0.01
            a = [_auc(-np.log(x.dist_min), x.fail), _auc(-np.log(x.lam_ratio.clip(1e-300)), x.fail), _auc(x.p / x.n6, x.fail)]
            L.append(" & ".join([f"{r:g}", f"{int(x.p.median())}", f"{100 * x.fail.mean():.1f}"] + [f"{v:.2f}" for v in q]
                                + [f"{int(x.fail[safe].sum())}/{int(safe.sum())}"] + [f2(v) for v in a]) + r" \\")
            note(f"branch {tag} ratio {r:g}: reps {len(x)}, fail {x.fail.mean():.3f}; delta quantiles 5/50/95 % {q[0]:.3f} {q[1]:.3f} {q[2]:.3f}; "
                 f"fail with delta>1% {int(x.fail[safe].sum())}/{int(safe.sum())}; AUC -log delta {a[0]:.2f}, -log lam1 {a[1]:.2f}, p/n6 {a[2]:.2f}")
        safe = d.dist_min > 0.01
        fs = d[d.fail & safe]
        note(f"branch {tag}: {len(d)} reps; delta>1%: {int(safe.sum())} reps with {len(fs)} failures (i_min of these {list(fs.i_min)}); "
             f"delta>5%: {int((d.dist_min > 0.05).sum())} reps with {int((d.fail & (d.dist_min > 0.05)).sum())} failures; "
             f"pooled AUC -log delta {_auc(-np.log(d.dist_min), d.fail):.3f}, -log lam1 {_auc(-np.log(d.lam_ratio.clip(1e-300)), d.fail):.3f}, "
             f"p/n6 {_auc(d.p / d.n6, d.fail):.3f}, p/neff {_auc(d.p / d.neff, d.fail):.3f}; "
             f"branch-point CPU median {d.cpu_bp.median():.2f}s max {d.cpu_bp.max():.0f}s; reps with a root residual >1e-8 {(d.bp_res_max > 1e-8).mean():.3f}")
        fx = RN / f"branch_exceptions_{tag}.csv"
        if fx.exists() and fx.stat().st_size > 5:
            x = pd.read_csv(fx)
            note(f"branch exceptions {tag}: {len(x)} failures with delta>1%; wrong roots among the 10 smallest eigenvalues {list(x.n_wrong10)}; "
                 f"relative error of a_hat at the smallest eigenvalue {x.err_a_min_eig.min():.3f} to {x.err_a_min_eig.max():.3f}, median over the 10 smallest "
                 f"{x.err_a_med10.min():.3f} to {x.err_a_med10.max():.3f}; truth residual max {x.truth_resid.max():.1e}")
        L.append(r"\midrule" if i < len(designs) - 1 else r"\bottomrule")
    if L[-1] == r"\midrule":
        L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    save("rn_branch", "\n".join(L))


def table_blocks():
    """Replications with a wrong block of roots (exact transform known): distance |a_hat - a|/|a| (homotopy_check.py)."""
    lab = {"n630_kernel": "630", "main_kernel": "1260"}
    L = [r"\begin{tabular}{rrrrcccc}", r"\toprule",
         r"$n$ & $p/\neff$ & Repl.\ no. & Wrong & $|\hat a-a|/|a|$ at & Median at & \multicolumn{2}{c}{Segment ends at true root} \\",
         r"\cmidrule(lr){7-8}",
         r" & & & roots & block start (\%) & sampled correct (\%) & from block start & in block \\", r"\midrule"]
    for t in ("n630_kernel", "main_kernel"):
        f = MC / f"homotopy_{t}.csv"
        if not f.exists():
            continue
        h = pd.read_csv(f)
        for (ratio, rep_), g in h.groupby(["ratio", "rep"]):
            w = g[g.wrong].sort_values("i")
            if w.empty:
                continue
            top = w.iloc[-1]
            L.append(f"{lab[t]} & {ratio:g} & {rep_} & {int(top.n_wrong)}/{int(top.p)} & {100 * top.dist:.1f} & {100 * g[~g.wrong].dist.median():.1f} & "
                     f"{'yes' if top.end_true else 'no'} & {int(w.end_true.sum())}/{len(w)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    save("rn_blocks", "\n".join(L))
    for t in ("main_kernel", "n630_kernel"):           # independent referee 22/12: the same check with 0.2% steps
        f0, f1 = MC / f"homotopy_{t}.csv", MC / f"homotopy_{t}_fine.csv"
        if not f1.exists():
            continue
        a0, a1 = pd.read_csv(f0), pd.read_csv(f1)
        k = ["ratio", "rep", "i"]
        m = a0.merge(a1, on=k, how="outer", suffixes=("", "_f"), indicator=True)
        both = m[m._merge == "both"]
        same_wrong = (a0.groupby(["ratio", "rep"]).n_wrong.first() == a1.groupby(["ratio", "rep"]).n_wrong.first()).all()
        note(f"homotopy fine {t} (step 0.2% on the kernel path and on the segment, against 2%): replications {a1.groupby(['ratio', 'rep']).ngroups}, "
             f"wrong count per replication identical: {bool(same_wrong)}; sampled eigenvalues {len(a1)} (matched {len(both)}); "
             f"segment endpoint (true root or not) identical in {int((both.end_true == both.end_true_f).sum())}/{len(both)}; "
             f"wrong-root eigenvalues ending at the true root {int(a1[a1.wrong].end_true.sum())}/{int(a1.wrong.sum())}, correct-root ones {int(a1[~a1.wrong].end_true.sum())}/{int((~a1.wrong).sum())}; "
             f"jumps {int(a1.n_jump.gt(0).sum())}")
        for lab, x in (("2%", a0), ("0.2%", a1)):         # matching rule and separation (independent referee, round 2)
            cl = []
            for _, y in x.groupby(["ratio", "rep"]):
                if y.wrong.any():
                    cl.append(int(((~y.wrong) & (y.lam > y.lam[y.wrong].max()) & y.end_true).sum()))
            note(f"homotopy endpoints {t} step {lab}: rel. distance to the true root, segments ending there max {x.end_rel[x.end_true].max():.1e}, "
                 f"others min {x.end_rel[~x.end_true].min():.3f}; replications with a wrong block {len(cl)}, each with a correct-root eigenvalue above the block "
                 f"whose segment ends at the true root: {all(c > 0 for c in cl)} (min count {min(cl)})")
        aff = a0.groupby(["ratio", "rep"]).wrong.transform("any")
        note(f"homotopy sampling {t}: screened replications {a0.groupby(['ratio', 'rep']).ngroups}, with a wrong block {int(a0[aff].groupby(['ratio', 'rep']).ngroups)}; "
             f"block segments {int(a0.wrong.sum())}; control segments {int((~a0.wrong).sum())}, of which {int((~a0.wrong & aff).sum())} in replications with a wrong block "
             f"and {int((~a0.wrong & ~aff).sum())} in the others")
        fm = MC / f"fail_map_{t}.csv"                   # same draws as root_grid: covariance failure (min d/d* < 0.1) of the affected draws
        if fm.exists():
            j = a0[aff].groupby(["ratio", "rep"]).size().reset_index().merge(pd.read_csv(fm)[["ratio", "rep", "minr_WA"]], on=["ratio", "rep"])
            note(f"homotopy failures {t}: replications with a wrong block {len(j)}, of which covariance failures (min d/d* < 0.1) {int((j.minr_WA < 0.1).sum())}; "
                 f"others: " + (", ".join(f"ratio {r.ratio:g} rep {int(r.rep)} min d/d* {r.minr_WA:.3f}" for r in j[j.minr_WA >= 0.1].itertuples()) or "none"))


def table_rules100():
    """The true root in 100 replications per row (root_grid.py, tags x100_*_r<ratio>)."""
    from scipy.stats import beta
    import root_grid
    panels = [("main_kernel", "State-kernel weights, $n=1260$"), ("n630_kernel", "State-kernel weights, $n=630$"),
              ("main_ewma", "Exponential weights, $n=1260$"), ("n630_ewma", "Exponential weights, $n=630$")]
    pc = lambda v: "--" if pd.isna(v) else f"{100 * v:.1f}"
    L = [r"\begin{tabular}{rrrccccccc}", r"\toprule",
         r" & & & \multicolumn{4}{c}{Exact $\breve m$} & \multicolumn{2}{c}{Kernel estimate} & \\",
         r"\cmidrule(lr){4-7} \cmidrule(lr){8-9}",
         r" & & & \multicolumn{3}{c}{Wrong root \%} & Repl.\ with a & \multicolumn{2}{c}{Discrep.\ $>$50\%, \%} & Max.\ truth \\",
         r"\cmidrule(lr){4-6} \cmidrule(lr){8-9}",
         r"$p/\neff$ & $p$ & Repl. & Kish-anch. & Largest $\operatorname{Im}$ & Contin. & wrong root (95\% bound, \%) & Kish-anch. & Contin. & residual \\", r"\midrule"]
    done = 0
    for i, (tag, lab) in enumerate(panels):
        fs = sorted(MC.glob(f"root_grid_x100_{tag}_r*_raw.csv"), key=lambda f: float(f.stem[:-4].rsplit("_r", 1)[-1]))
        if not fs:
            continue
        L.append(rf"\multicolumn{{10}}{{l}}{{\emph{{{lab}}}}} \\")
        for f in fs:
            d = root_grid.load_raw(f)
            ex = d[d.truth_resid.notna()]
            nbad = int((ex.truth_resid > 1e-6).sum())       # the true root itself is not computed accurately: left out
            ex = ex[ex.truth_resid <= 1e-6]
            k = int((ex.wrong_exact_sweep > 0).sum()); m = len(ex)
            ub = beta.ppf(0.975, k + 1, m - k) if k < m else 1.0
            mx = ex["wrong_exact_maxim"].mean() if "wrong_exact_maxim" in ex else np.nan
            L.append(" & ".join([f"{d.ratio.iloc[0]:g}", f"{int(d.p.iloc[0])}", f"{m}", pc(ex.wrong_exact_kish.mean()), pc(mx),
                                 pc(ex.wrong_exact_sweep.mean()), f"{k} ({100 * ub:.1f})", pc(ex.wrong_kernel_kish.mean()),
                                 pc(ex.wrong_kernel_sweep.mean()), f"{ex.truth_resid.max():.0e}".replace("e-0", "e-")]) + r" \\")
            note(f"rules100 {tag} ratio {d.ratio.iloc[0]:g}: exact reps {m}; reps with a wrong root (contin., exact) {k}, 95% upper bound {ub:.3f}; "
                 f"wrong share contin. exact {100 * ex.wrong_exact_sweep.mean():.2f}%, kernel {100 * ex.wrong_kernel_sweep.mean():.2f}%; "
                 f"kish exact {100 * ex.wrong_exact_kish.mean():.2f}%; maxIm {100 * mx:.2f}%; truth resid max {ex.truth_resid.max():.1e}; "
                 f"reps left out with truth resid > 1e-6: {nbad}; wrong reps with n_w6<p {int((ex[ex.wrong_exact_sweep > 0].n_w6 < ex.p.iloc[0]).sum())}, all reps with n_w6<p {int((ex.n_w6 < ex.p.iloc[0]).sum())}; restarts exact {int(ex.restart_exact_sweep.sum())}")
            done += 1
            fx = RN / f"exact_path_{tag}_r{f.stem[:-4].rsplit('_r', 1)[-1]}.csv"
            if fx.exists():
                x = pd.read_csv(fx); wr = x.wrong_exact_sweep > 0
                q = lambda v: f"min {v.min():.1e} median {v.median():.1e} max {v.max():.1e}"
                note(f"exact path {tag} ratio {d.ratio.iloc[0]:g}: delta_exact (rel. distance of the exact path from the nearest branch point) "
                     f"in the {int(wr.sum())} reps with a wrong root {q(x.delta_exact[wr])}; in {int((~wr).sum())} reps without {q(x.delta_exact[~wr])}; "
                     f"branch points found {x.n_bp.min()}-{x.n_bp.max()}")
        L.append(r"\midrule" if i < len(panels) - 1 else r"\bottomrule")
    if L[-1] == r"\midrule":
        L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    fr = RN / "exact_rerun.csv"
    if fr.exists():
        r = pd.read_csv(fr)
        for (tag, ratio), g in r.groupby(["tag", "ratio"]):
            note(f"exact rerun {tag} ratio {ratio:g}: of {len(g)} reps with a wrong root (base: eta 1e-4, step 2%), still wrong with step 0.2%: {int((g.wrong_step > 0).sum())}, "
                 f"with eta 1e-6: {int((g.wrong_eta > 0).sum())}; wrong share base {100 * g.wrong_base.mean():.2f}% step {100 * g.wrong_step.mean():.2f}% eta {100 * g.wrong_eta.mean():.2f}%; "
                 f"max |wrong_eta - wrong_base| {(g.wrong_eta - g.wrong_base).abs().max():.3f}; accepted jumps {int(g[['jump_base', 'jump_step', 'jump_eta']].values.sum())}; "
                 f"median CPU per rep base {g.cpu_base.median():.0f}s step {g.cpu_step.median():.0f}s; truth resid max {r[['resid_base', 'resid_step', 'resid_eta']].values.max():.1e}")
        st = r[r.wrong_step > 0]
        nw = [pd.read_csv(MC / f"root_grid_x100_{x.tag}_r{x.ratio:g}_raw.csv").set_index("rep").loc[x.rep, ["n_w6", "p"]] for x in st.itertuples()]
        note("exact rerun still wrong with step 0.2%: " + "; ".join(f"{x.tag} ratio {x.ratio:g} rep {x.rep} n_w6 {int(v.n_w6)} p {int(v.p)}" for x, v in zip(st.itertuples(), nw))
             + f"; n_w6<p in {sum(int(v.n_w6 < v.p) for v in nw)}/{len(nw)}")
        note(f"exact rerun total: {len(r)} reps, still wrong with step 0.2% {len(st)} (wrong share unchanged in {int((st.wrong_step == st.wrong_base).sum())}), with eta 1e-6 {int((r.wrong_eta > 0).sum())}; "
             f"CPU step/base median ratio {(r.cpu_step / r.cpu_base).median():.1f}")
    fp = RN / "precision_check_summary.jsonl"
    if fp.exists():                     # certified continuation in 40 digits (precision_check.py)
        import json
        P = [json.loads(x) for x in fp.read_text().splitlines() if x.strip()]
        for x in sorted(P, key=lambda x: (x["kind"], x["tag"], x["ratio"], x["rep"])):
            e = x["exact"]
            head = (f"precision check {x['kind']} {x['tag']} ratio {x['ratio']:g} rep {x['rep']} (p {x['p']}): exact path polygon {e['nodes']} nodes, "
                    f"{e['steps']} certified steps, min rel. distance of polygon from a branch point {e['dmin_rel']:.1e}, min rel. certified radius {e['rad_min']:.1e}, "
                    f"max rel. sensitivity |dX/da| |a|/|X| {e['sens']:.0f}, max residual {e['fmax']:.0e}; certified wrong share {100 * x['exact_wrong_cert']:.1f}%")
            if x["kind"] == "exact":
                note(head + f"; double-precision wrong share {100 * x['double_wrong']:.1f}%; certified = reference (rel. 1e-6) at {x['cert_eq_ref']}/{x['p']}, "
                     f"= double sweep at {x['cert_eq_double']}/{x['p']}; CPU {x['cpu'] / 60:.0f} min")
            else:
                k = x["kernel"]
                note(head + f"; kernel path polygon {k['nodes']} nodes, {k['steps']} certified steps, min rel. distance from a branch point {k['dmin_rel']:.1e}, "
                     f"min rel. radius {k['rad_min']:.1e}; certified = double kernel sweep at {x['kernel_cert_eq_double']}/{x['p']} (discrepancy >50% at {x['kernel_disc_double']})")
                for g in x["segments"]:
                    note(f"precision check segment {x['tag']} ratio {x['ratio']:g} rep {x['rep']} eigenvalue {g['i']}: |a_hat-a|/|a| {g['dist']:.4f}; certified end vs reference {g['cert_vs_ref']:.4f}, "
                         f"double end vs reference {g['double_vs_ref']:.4f}, certified vs double {g['cert_vs_double']:.1e}; {g['steps']} steps, min rel. radius {g['rad_min']:.3f}")
        sys.path.insert(0, str(ROOT / "05_root_note" / "code"))
        import precision_check as PC                  # branch points found, as in precision_check.run
        cnt = []
        for x in P:
            pp, tau, w, _ = PC.draw({"main_kernel": 1260, "n630_kernel": 630}[x["tag"]], x["ratio"], x["rep"])
            wp = w[w > 0]; z, _, bres = PC.branch_points(wp, pp, rel_floor=1e-30)
            r = len(np.unique(wp[wp > 1e-30 * wp.max()]))
            cnt.append((int(((bres < 1e-8) & (z.imag > 0)).sum()), r - 1, int(wp.size), r))
        note("precision check branch points found (of r-1; positive weights, of which above 1e-30 max): " + "; ".join(
            f"{x['kind']} {x['tag']} ratio {x['ratio']:g} rep {x['rep']}: {c[0]} of {c[1]} ({c[2]}, {c[3]})" for x, c in zip(P, cnt)))
        ex = [x for x in P if x["kind"] == "exact"]
        note(f"precision check exact total: {len(ex)} reps; certified = reference at every eigenvalue in {sum(x['cert_eq_ref'] == x['p'] for x in ex)}; "
             f"min rel. radius {min(x['exact']['rad_min'] for x in ex):.1e} to {max(x['exact']['rad_min'] for x in ex):.1e}; "
             f"polygon distance from branch points {min(x['exact']['dmin_rel'] for x in ex):.1e} to {max(x['exact']['dmin_rel'] for x in ex):.1e}; "
             f"CPU {min(x['cpu'] for x in ex) / 60:.0f} to {max(x['cpu'] for x in ex) / 60:.0f} min")
    if done:
        save("rn_rules100", "\n".join(L))


def table_wesper():
    """WA-NL, CV and WeSpeR run to 400 epochs (05_root_note/code/wesper_conv.py)."""
    f = RN / "wesper_conv_e400.csv"
    d = pd.read_csv(f)
    lab = {"kernel": "State-kernel", "ewma": "Exponential"}
    L = [r"\begin{tabular}{llcccccccccc}", r"\toprule",
         r" & & \multicolumn{3}{c}{PRIAL} & \multicolumn{4}{c}{GMV loss} & \multicolumn{3}{c}{CPU seconds} \\",
         r"\cmidrule(lr){3-5} \cmidrule(lr){6-9} \cmidrule(lr){10-12}",
         r"Weights & $p/\neff$ & WA-NL & CV & WeSpeR & WA-NL & CV & WeSpeR & WeSpeR$-$WA-NL (s.e.) & WA-NL & CV & WeSpeR \\", r"\midrule"]
    for k in ("kernel", "ewma"):
        for i, (r, g) in enumerate(d[d.kind == k].groupby("ratio")):
            df = g.gmv_WS - g.gmv_WA
            se = df.std(ddof=1) / np.sqrt(len(g))
            lo = [c for c in g if c.startswith("loss_")]
            L.append(f"{lab[k] if i == 0 else ''} & {r:g} & {g.prial_WA.mean():.3f} & {g.prial_CV.mean():.3f} & {g.prial_WS.mean():.3f} & "
                     f"{g.gmv_WA.mean():.3f} & {g.gmv_CV.mean():.3f} & {g.gmv_WS.mean():.3f} & ${df.mean():+.4f}$ ({se:.4f}) & "
                     f"{g.cpu_WA.mean():.2f} & {g.cpu_CV.mean():.2f} & {g.cpu_WS.mean():.0f} \\\\")
            note(f"wesper e400 {k} ratio {r:g}: reps {len(g)}, p {int(g.p.iloc[0])}; PRIAL WA {g.prial_WA.mean():.4f} CV {g.prial_CV.mean():.4f} WS {g.prial_WS.mean():.4f} Kish {g.prial_Kish.mean():.4f}; "
                 f"GMV WA {g.gmv_WA.mean():.4f} CV {g.gmv_CV.mean():.4f} WS {g.gmv_WS.mean():.4f} OR {g.gmv_OR.mean():.4f}; WS-WA {df.mean():+.4f} (se {se:.4f}), WS<WA in {int((df < 0).sum())}/{len(g)}; "
                 f"WS-CV {(g.gmv_WS - g.gmv_CV).mean():+.4f} (se {(g.gmv_WS - g.gmv_CV).std(ddof=1) / np.sqrt(len(g)):.4f}); PRIAL WS-WA {(g.prial_WS - g.prial_WA).mean():+.4f} "
                 f"(se {(g.prial_WS - g.prial_WA).std(ddof=1) / np.sqrt(len(g)):.4f}), WS>WA in {int((g.prial_WS > g.prial_WA).sum())}; "
                 f"CPU WA {g.cpu_WA.mean():.3f} CV {g.cpu_CV.mean():.3f} WS {g.cpu_WS.mean():.0f} ({g.cpu_WS.min():.0f}-{g.cpu_WS.max():.0f}); "
                 f"median WeSpeR loss at " + ", ".join(f"{c[5:]} epochs {g[c].median():.4f}" for c in lo)
                 + f"; relative change 300->400 median {((g.loss_400 - g.loss_300) / g.loss_300).median():+.3f}")
        f2 = RN / "wesper_conv_e1000.csv"
        if f2.exists():
            g = pd.read_csv(f2); g = g[g.kind == k]
            df = g.gmv_WS - g.gmv_WA
            se = df.std(ddof=1) / np.sqrt(len(g))
            ch = 100 * (g.loss_1000 / g.loss_900 - 1)
            L.append(f" & 1, 1000 ep. & {g.prial_WA.mean():.3f} & {g.prial_CV.mean():.3f} & {g.prial_WS.mean():.3f} & "
                     f"{g.gmv_WA.mean():.3f} & {g.gmv_CV.mean():.3f} & {g.gmv_WS.mean():.3f} & ${df.mean():+.4f}$ ({se:.4f}) & "
                     f"{g.cpu_WA.mean():.2f} & {g.cpu_CV.mean():.2f} & {g.cpu_WS.mean():.0f} \\\\")
            note(f"wesper e1000 {k} ratio 1: reps {len(g)}; PRIAL WA {g.prial_WA.mean():.4f} CV {g.prial_CV.mean():.4f} WS {g.prial_WS.mean():.4f}; "
                 f"GMV WA {g.gmv_WA.mean():.4f} CV {g.gmv_CV.mean():.4f} WS {g.gmv_WS.mean():.4f}; WS-WA {df.mean():+.4f} (se {se:.4f}), WS>WA in {int((df > 0).sum())}/{len(g)}; "
                 f"PRIAL WS-WA {(g.prial_WS - g.prial_WA).mean():+.4f} (se {(g.prial_WS - g.prial_WA).std(ddof=1) / np.sqrt(len(g)):.4f}); "
                 f"CPU WS {g.cpu_WS.mean():.0f} ({g.cpu_WS.min():.0f}-{g.cpu_WS.max():.0f}); loss change 900->1000: median {ch.median():+.2f}%, range {ch.min():+.2f}% to {ch.max():+.2f}%, "
                 f"|change|<0.5% in {int((ch.abs() < 0.5).sum())}/{len(g)}; loss change 400->1000 median {100 * (g.loss_1000 / g.loss_400 - 1).median():+.1f}%")
        f3 = RN / "wesper_conv_kfail.csv"                # independent referee 22/12: where WA-NL fails
        if k == "kernel" and f3.exists():
            for r, g0 in pd.read_csv(f3).groupby("ratio"):
                g = g0[g0.prial_WS.notna()] if "prial_WS" in g0 else g0.iloc[:0]   # replications in which WeSpeR finished
                note(f"wesper kfail kernel ratio {r:g}: all {len(g0)} reps: failures (min d/d* < 0.1) WA {int((g0.minr_WA < 0.1).sum())} CV {int((g0.minr_CV < 0.1).sum())}; "
                     f"GMV mean WA {g0.gmv_WA.mean():.4f} CV {g0.gmv_CV.mean():.4f}, median WA {g0.gmv_WA.median():.4f} CV {g0.gmv_CV.median():.4f}; WeSpeR finished in {len(g)}")
                if g.empty:
                    L.append(f" & {r:g} & {g0.prial_WA.mean():.3f} & {g0.prial_CV.mean():.3f} & -- & {g0.gmv_WA.mean():.3f} & {g0.gmv_CV.mean():.3f} & -- & -- & "
                             f"{g0.cpu_WA.mean():.2f} & {g0.cpu_CV.mean():.2f} & -- \\\\")
                    continue
                df = g.gmv_WS - g.gmv_WA
                se = df.std(ddof=1) / np.sqrt(len(g))
                L.append(f" & {r:g} & {g.prial_WA.mean():.3f} & {g.prial_CV.mean():.3f} & {g.prial_WS.mean():.3f} & "
                         f"{g.gmv_WA.mean():.3f} & {g.gmv_CV.mean():.3f} & {g.gmv_WS.mean():.3f} & ${df.mean():+.4f}$ ({se:.4f}) & "
                         f"{g.cpu_WA.mean():.2f} & {g.cpu_CV.mean():.2f} & {g.cpu_WS.mean():.0f} \\\\")
                nerr = int(g0.ws_error.fillna("").astype(str).str.len().gt(0).sum()) if "ws_error" in g0 else 0
                note(f"wesper kfail kernel ratio {r:g}: reps {len(g)}, WeSpeR stopped with an exception in {nerr} (means over the others: "
                     + "; ".join(sorted(set(g0.ws_error.dropna().astype(str)) - {""}) if "ws_error" in g0 else []) + f"), p {int(g.p.iloc[0])}; PRIAL WA {g.prial_WA.mean():.4f} CV {g.prial_CV.mean():.4f} WS {g.prial_WS.mean():.4f}; "
                     f"GMV mean WA {g.gmv_WA.mean():.4f} CV {g.gmv_CV.mean():.4f} WS {g.gmv_WS.mean():.4f}; GMV median WA {g.gmv_WA.median():.4f} CV {g.gmv_CV.median():.4f} WS {g.gmv_WS.median():.4f}; "
                     f"WS-WA {df.mean():+.4f} (se {se:.4f}), WS<WA in {int((df < 0).sum())}/{len(g)}; WS-CV {(g.gmv_WS - g.gmv_CV).mean():+.4f} (se {(g.gmv_WS - g.gmv_CV).std(ddof=1) / np.sqrt(len(g)):.4f}), WS<CV in {int((g.gmv_WS < g.gmv_CV).sum())}/{len(g)}; "
                     f"failures (min d/d* < 0.1) WA {int((g.minr_WA < 0.1).sum())} CV {int((g.minr_CV < 0.1).sum())} WS {int((g.minr_WS < 0.1).sum())}; min ratio WS {g.minr_WS.min():.3f}; "
                     f"CPU WS {g.cpu_WS.mean():.0f} ({g.cpu_WS.min():.0f}-{g.cpu_WS.max():.0f}); loss change 300->400 median {100 * ((g.loss_400 - g.loss_300) / g.loss_300).median():+.2f}%, "
                     f"range {100 * ((g.loss_400 - g.loss_300) / g.loss_300).min():+.2f}% to {100 * ((g.loss_400 - g.loss_300) / g.loss_300).max():+.2f}%, "
                     f"loss rises 300->400 in {int((g.loss_400 > g.loss_300).sum())}/{len(g)}")
                fw = g.minr_WA < 0.1
                note(f"wesper kfail kernel ratio {r:g} split: WA fails in {int(fw.sum())} (GMV WA {', '.join(f'{v:.2f}' for v in g.gmv_WA[fw])}; WS there {', '.join(f'{v:.2f}' for v in g.gmv_WS[fw])}); "
                     f"elsewhere WS<WA in {int((df[~fw] < 0).sum())}/{int((~fw).sum())}, median WS-WA {df[~fw].median():+.3f}; median WS-CV all {(g.gmv_WS - g.gmv_CV).median():+.3f}; "
                     f"WS min d/d* < 0.5 in {int((g.minr_WS < 0.5).sum())}")
                for _, c in g0[g0.prial_WS.isna()].iterrows():
                    note(f"wesper kfail kernel ratio {r:g} rep {int(c.rep)} (WeSpeR stopped): WA min d/d* {c.minr_WA:.1e}, GMV WA {c.gmv_WA:.2f} CV {c.gmv_CV:.3f}, CV min d/d* {c.minr_CV:.2f}")
        L.append(r"\midrule" if k == "kernel" else r"\bottomrule")
    L.append(r"\end{tabular}")
    save("rn_wesper", "\n".join(L))


def table_demean():
    """Notes only: sensitivity to demeaning (05_root_note/code/demean_check.py, independent referee 22/12)."""
    f = RN / "demean_check.csv"
    if not f.exists():
        raise FileNotFoundError(f)
    d = pd.read_csv(f)
    for r, g in d.groupby("ratio"):
        x = g.dropna(subset=["dshift_med"])
        dg = g.gmv_WA_dem - g.gmv_WA_unc
        fu, fd = g.minr_WA_unc < 0.1, g.minr_WA_dem < 0.1
        note(f"demean ratio {r:g} pairs: WA fails in both {int((fu & fd).sum())}, uncentred only {int((fu & ~fd).sum())}, demeaned only {int((~fu & fd).sum())}; "
             f"sum of v {x.sum_v.min():.6f}-{x.sum_v.max():.6f} (raw, = 1 - 1/n)")
        note(f"demean ratio {r:g}: reps {len(g)}, p {int(g.p.iloc[0])}; failures WA uncentred {int((g.minr_WA_unc < 0.1).sum())} demeaned {int((g.minr_WA_dem < 0.1).sum())}, "
             f"CV {int((g.minr_CV_unc < 0.1).sum())} / {int((g.minr_CV_dem < 0.1).sum())}; GMV median WA {g.gmv_WA_unc.median():.4f} / {g.gmv_WA_dem.median():.4f}, "
             f"CV {g.gmv_CV_unc.median():.4f} / {g.gmv_CV_dem.median():.4f}; GMV WA dem-unc median {dg.median():+.4f}; "
             f"exact d with w vs v (first {len(x)} reps): rel. difference median {x.dshift_med.median():.1e}, max {x.dshift_max.max():.1e}, "
             f"at the smallest eigenvalue median {x.dshift_min_eig.median():.1e} max {x.dshift_min_eig.max():.1e}; truth resid max {x.truth_resid.max():.1e}")


if __name__ == "__main__":
    only = sys.argv[1:]
    for fn in (table_accuracy, table_designs, table_failmap, table_lammin, table_branch, table_blocks, table_rules100, table_wesper, table_demean):
        if only and fn.__name__[6:] not in only:
            continue
        fn()
    if not only:
        (OUT / "numbers_rootnote.txt").write_text("\n".join(NOTES) + "\n", encoding="utf-8")
