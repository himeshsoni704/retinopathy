#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export REPO="${REPO:-$PWD}"
export RUN_DIR="${RUN_DIR:-$REPO/runs/blur-replication-full-v1}"
py="${PYTHON:-$HOME/Downloads/.venv/bin/python}"
mkdir -p "$RUN_DIR"
exec 9>"$RUN_DIR/.lock"
flock -n 9 || { echo "Already running"; exit 1; }
trap 'echo "FAILED at line $LINENO. Correct the error and rerun to resume."' ERR
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "Start $(date -Is) $RUN_DIR"
"$py" -m unittest discover -s tests -p 'test_blur_*.py' -v
"$py" -u -m dr.blur_replication
