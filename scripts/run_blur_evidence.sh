#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root="${REPO:-$PWD}"
py="${PYTHON:-$HOME/Downloads/.venv/bin/python}"
out="${RUN_DIR:-$root/runs/blur-evidence-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$root/runs"
exec 9>"$root/runs/.blur-evidence.lock"
flock -n 9 || { echo 'Evidence study already running'; exit 1; }
trap 'echo "FAILED. Review the traceback above. Do not use incomplete outputs."' ERR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "Start $(date -Is) | $out"
"$py" -m unittest discover -s tests -p 'test_blur_*.py' -v
"$py" -u -m dr.blur_evidence --root "$root" --out "$out"
