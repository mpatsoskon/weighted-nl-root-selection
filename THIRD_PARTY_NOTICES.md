# Third-party notices

`01_novelty_data_replication/code/covest/shrinkage.py` contains:

* `analytical_nl` / `_analytical_nl_from_eigs`: analytical nonlinear shrinkage, Ledoit, O. and Wolf, M. (2020),
  "Analytical nonlinear shrinkage of large-dimensional covariance matrices", *Annals of Statistics* 48(5),
  3043–3065, implemented from the formulas of that paper (Epanechnikov kernel, its Hilbert transform, locally
  adaptive bandwidths, and the shrinkage formulas for p <= n and p > n). It contains no code of the authors.
  (Releases v1.0 to v1.4 of this repository contained instead an implementation written to reproduce the authors'
  MATLAB function `analytical_shrinkage.m`; the two give the same shrunk eigenvalues up to rounding, a relative
  difference below 2e-15 in our checks.)
* `qis`: quadratic-inverse shrinkage, Ledoit, O. and Wolf, M. (2022), "Quadratic shrinkage for large covariance
  matrices", *Bernoulli* 28(3), 1519–1547, ported from `QIS.m` / `QIS.py` of the covShrinkage repositories
  (https://github.com/oledoit/covShrinkage, https://github.com/pald22/covShrinkage), which are distributed under
  the MIT License, reproduced below. `qis` is used only by `dcc_nl.py` and not for any result of the paper.

```
MIT License

Copyright (c) 2022 oledoit

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

`01_novelty_data_replication/code/covest/dcc_nl.py` is an independent implementation of DCC-NL (Engle, Ledoit
and Wolf 2019, *JBES*) from the description in that paper; it is imported by `swnl.py` but not used for any result
of this paper. WeSpeR (Oriol 2024) is not redistributed; see README.
