#!/bin/bash
# Experiments 1 and 2 on the local GPU (in WSL): bash run_local.sh; keep the laptop plugged in.
# R: output folder; scripts run from experiments/ with the v1 code on PYTHONPATH
cd "$(dirname "$0")"; R=$PWD/results/rtx5060; cd experiments; export PYTHONPATH=~/sage/v1; PY=~/sage/.venv/bin/python; set -eo pipefail
# tee keeps a log of the console output next to the CSVs
$PY exp1_kernel_error.py | tee $R/exp1.log
$PY exp2_speed.py | tee $R/exp2.log
