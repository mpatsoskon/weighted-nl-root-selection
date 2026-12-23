# Replication files: Root Selection for Analytical Nonlinear Shrinkage of Weighted Sample Covariance Matrices

Konstantinos Batsos (kbatsos@yahoo.gr)

This repository contains the code, the per-replication results and the table script for the paper. Every table
and the simulation results quoted in its text can be rebuilt from the files here, without rerunning the simulations
(exceptions are listed under "What is not produced by the table script"; results on return data belong to the companion paper):

```
cd 04_writing_submission/code
python make_tables_rootnote.py
```

This writes `04_writing_submission/paper/tables/*.tex` (the nine tables of the paper) and
`numbers_rootnote.txt`, the notes from which the simulation numbers in the text that are not in a table are taken.
The output is byte-for-byte identical to the tables of the submitted version. The script only reads the result files.

## Layout

The folder names follow the authors' working directories, so that the scripts run unchanged.

| Folder | Contents |
|---|---|
| `02_SWNL_implementation_MC/code/swnl.py` | WA-NL (continuation rule, Section 4), cross-validated eigenvalues, the Kish formula, weights |
| `01_novelty_data_replication/code/covest/` | the equal-weight analytical nonlinear shrinkage it builds on |
| `02_SWNL_implementation_MC/code/tests/` | simulation designs (`root_grid.py`), the exact reference root (`truth.py`, `root_truth.py`), failure map (`fail_map.py`), homotopy check (`homotopy_check.py`), closed form for exponential weights (`compare_closed_form.py`) |
| `05_root_note/code/` | branch points (`branch_points.py`, `branch_diag_mc.py`, `branch_exceptions.py`), exact-path reruns (`exact_path_check.py`, `exact_rerun.py`), certified continuation in 40-digit arithmetic (`precision_check.py`), demeaning (`demean_check.py`), WeSpeR (`wesper_conv.py`) |
| `*/results/` | one row per replication (or per examined eigenvalue), with ratio and replication number as the draw identifier |
| `04_writing_submission/code/make_tables_rootnote.py` | all tables and text numbers |
| `run_all.sh` | the commands that produced the result files |

## Tables and their sources

| Table | Function in `make_tables_rootnote.py` | Result files | Script |
|---|---|---|---|
| 1 Accuracy | `table_accuracy` | `root_grid_main_kernel*`, `root_grid_main_ewma*` | `root_grid.py` |
| 2 Root rules, 100 replications | `table_rules100` | `root_grid_x100_*_raw.csv`, `exact_rerun.csv`, `exact_path_*.csv`, `precision_check_*` | `root_grid.py`, `exact_rerun.py`, `exact_path_check.py`, `precision_check.py` |
| 3 Designs | `table_designs` | `root_grid_{rho10,rho15,rho50,cont,t5,n630}_*` | `root_grid.py` |
| 4, 5 Failure map and bins | `table_failmap` | `fail_map_*.csv` | `fail_map.py` |
| 6 Wrong blocks | `table_blocks` | `homotopy_*.csv` (2% and 0.2% step) | `homotopy_check.py` |
| 7 Branch points | `table_branch` | `branch_diag_*.csv`, `branch_exceptions_*.csv` | `branch_diag_mc.py`, `branch_exceptions.py` |
| 8 Smallest eigenvalue | `table_lammin` | `fail_map_*.csv` | `fail_map.py` |
| 9 WeSpeR | `table_wesper` | `wesper_conv_{e400,e1000,kfail}.csv` | `wesper_conv.py` |
| (text) Demeaning | `table_demean` | `demean_check.csv` | `demean_check.py` |

## What is not produced by the table script

* The agreement of WA-NL with the closed form for exponential weights: `compare_closed_form.py` (a separate check).
* The check of the branch-point computation in 80-digit arithmetic on small polynomials: `branch_points.py` (mpmath).
* The sensitivity of the failures to the weight floor in five draws and the comparison of the Hilbert transform of the
  Epanechnikov kernel at eight points were checks run interactively during the revision; they are not archived here.
* Results on return data (Section 6 of the paper) belong to the companion paper and are not part of this repository.

## Seeds

Every replication draws from `numpy.random.default_rng` with a seed sequence that identifies it:
`root_grid.py`, `fail_map.py` and `homotopy_check.py` use `[31, n, 100·rho, 100·ratio, weight kind, ...]`
(the same draws in the same order, so that the three scripts see the same samples); `exact_path_check.py`
replays them; `branch_diag_mc.py` uses seed 20261220, `wesper_conv.py` `[20261221, kind, 100·ratio, rep]`,
`demean_check.py` `[41, n, 100·ratio, rep]`.

## Environments

* `requirements.txt` (Python 3.11.16): everything except WeSpeR.
* `requirements-wesper.txt` (Python 3.12.14): `wesper_conv.py` only, with the WeSpeR code of Oriol
  (https://github.com/nlcvbo/WeSpeR, commit `1df4890`) cloned into `02_SWNL_implementation_MC/external/WeSpeR`.
  It is not redistributed here. In one replication (`kfail`, ratio 2.5, replication 0) WeSpeR stops with a
  `ZeroDivisionError`; the result file records the message in `ws_error`.

Computing times in the paper are seconds on one core of a 10-core Apple laptop, with `OMP_NUM_THREADS=1`.

## Licence

MIT (see `LICENSE`), for the code and the result files. In `covest/shrinkage.py` the analytical nonlinear
shrinkage of Ledoit and Wolf (2020) is implemented from the formulas of their paper, and QIS is ported from the
authors' MIT-licensed code; see `THIRD_PARTY_NOTICES.md`.
