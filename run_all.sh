#!/bin/bash
# The commands that produced the result files in this repository (each run is long; the result files are
# included, so this script is documentation more than something to run in one go). Run from the repository root.
# Environments: env "wanl" (requirements.txt) for everything except the WeSpeR runs, which use env "wesper"
# (requirements-wesper.txt) and the WeSpeR code at commit 1df4890 of https://github.com/nlcvbo/WeSpeR, cloned into
# 02_SWNL_implementation_MC/external/WeSpeR.
set -eu
export OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
ROOTDIR=$(pwd)

# Tables 1-5 and 8: design grid (seed 31 per ratio), 100-replication exact-root rows, failure map
cd "$ROOTDIR/02_SWNL_implementation_MC/code/tests"
while read -r line; do python root_grid.py $line; done < jobs_grid.txt
for r in 0.5 1 1.2 1.5 1.9 2.1 2.5 3; do python root_grid.py x100_main_kernel_r$r n=1260 w=kernel rho=0.25 ratios=$r reps=100 exact=100; done
for r in 0.5 1 1.5 1.9 2.5 3; do python root_grid.py x100_n630_kernel_r$r n=630 w=kernel rho=0.25 ratios=$r reps=100 exact=100 --maxim; done
for r in 1 1.5 2.5 3; do python root_grid.py x100_main_ewma_r$r n=1260 w=ewma rho=0.25 ratios=$r reps=100 exact=100; done
for r in 1 1.9 3; do python root_grid.py x100_n630_ewma_r$r n=630 w=ewma rho=0.25 ratios=$r reps=100 exact=100 --maxim; done
python fail_map.py main_kernel n=1260 w=kernel rho=0.25 ratios=0.5,1,1.2,1.5,1.9,2.1,2.5,3 reps=200
python fail_map.py n630_kernel n=630 w=kernel rho=0.25 ratios=0.5,1,1.2,1.5,1.9,2.1,2.5,3 reps=200
python fail_map.py rho10_kernel n=1260 w=kernel rho=0.1 ratios=0.5,1,1.2,1.5,1.9,2.1,2.5,3 reps=200
python fail_map.py rho50_kernel n=1260 w=kernel rho=0.5 ratios=0.5,1,1.2,1.5,1.9 reps=200
python fail_map.py main_ewma n=1260 w=ewma rho=0.25 ratios=1,1.5,2.5,3 reps=200
python fail_map.py main_epan n=1260 w=epan rho=0.25 ratios=0.5,0.8,1,1.2,1.5,1.9 reps=200

# Table 6: homotopy check, 2% and 0.2% step control
python homotopy_check.py main_kernel n=1260 w=kernel rho=0.25 ratios=1.9,2.1,2.5
python homotopy_check.py n630_kernel n=630 w=kernel rho=0.25 ratios=1.9,2.5
python homotopy_check.py main_kernel_fine n=1260 w=kernel rho=0.25 ratios=1.9,2.1,2.5 step=0.002 kstep=0.002
python homotopy_check.py n630_kernel_fine n=630 w=kernel rho=0.25 ratios=1.9,2.5 step=0.002 kstep=0.002

# Table 7, exact-path checks, demeaning, WeSpeR (Table 9)
cd "$ROOTDIR/05_root_note/code"
python branch_diag_mc.py kernel1260 ratios=1,1.2,1.5,1.9,2.1,2.5 reps=200 n=1260 w=kernel
python branch_diag_mc.py kernel630 ratios=1,1.5,1.9,2.5 reps=200 n=630 w=kernel
python branch_diag_mc.py ewma1260 ratios=1.5,2.5,3 reps=100 n=1260 w=ewma
python branch_exceptions.py kernel1260 n=1260
python branch_exceptions.py kernel630 n=630
for a in "main_kernel n=1260 ratio=2.5" "n630_kernel n=630 ratio=2.5" "n630_kernel n=630 ratio=3" "main_kernel n=1260 ratio=3"; do
  python exact_path_check.py $a
done
python exact_rerun.py procs=10
rm -f ../results/precision_check_summary.jsonl; python precision_check.py procs=6     # certified 40-digit continuation, six replications (6 to 17 min each)
python demean_check.py reps=100 exact=20 ratios=1,1.5,1.9,2.5 procs=4
WESPER_PY=${WESPER_PY:-python}   # the interpreter of env "wesper"
$WESPER_PY wesper_conv.py e400 reps=10 epochs=400 ratios=0.5,1
$WESPER_PY wesper_conv.py e1000 reps=10 epochs=1000 ratios=1
$WESPER_PY wesper_conv.py kfail reps=10 epochs=400 ratios=1.9,2.5 w=kernel

# All tables and text numbers
cd "$ROOTDIR/04_writing_submission/code"
python make_tables_rootnote.py
