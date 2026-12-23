"""EWMA weights: WA-NL (discrete equation, continuation rule) against the closed form of
Oriol (2025, Prop. 5.5.1), both evaluated at the same kernel estimate of m. Prints the relative
difference of the shrunk eigenvalues and their distance to the oracle.
Usage: python compare_closed_form.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from swnl import analytical_nl_weighted, ewma_nl_closed_form, ewma_weights, half_life_for_neff  # noqa: E402
from validate_weighted_nl import population  # noqa: E402

rng = np.random.default_rng(3)
n = 1260
print("   p   rho | rel. diff WA-NL vs closed form | eig-err WA-NL  closed form")
for p, rho in [(100, 0.5), (250, 0.25), (400, 0.25), (600, 0.25), (250, 0.1)]:
    Sig, half = population(p, rng)
    dec = 0.5 ** (1 / half_life_for_neff(n, rho))
    w = ewma_weights(n, decay=dec)
    X = rng.standard_normal((n, p)) @ half.T
    _, dA, info = analytical_nl_weighted(X, w, False, True, True)
    _, dB = ewma_nl_closed_form(X, dec, False, True)
    u = info["u"]
    dor = np.einsum("ij,jk,ki->i", u.T, Sig, u)
    err = lambda d: np.linalg.norm(d - dor) / np.linalg.norm(dor)
    print(f"{p:4d} {rho:5.2f} | {np.linalg.norm(dA - dB) / np.linalg.norm(dA):28.2e} | {err(dA):12.4f} {err(dB):12.4f}")
