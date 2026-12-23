#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export REPO="${REPO:-$PWD}"
out="${RUN_DIR:-$REPO/runs/blur-extension-v1}"
base="${BASE_RUN:-$REPO/runs/blur-replication-full-v1}"
py="${PYTHON:-$HOME/Downloads/.venv/bin/python}"
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || { echo 'Already running in this directory.'; exit 1; }
trap 'echo "FAILED at line $LINENO. Read the traceback and resume with the same command."' ERR
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ -z "${FGADR:-}" ]]; then
    for path in "$REPO/../FGADR" "$REPO/../retinopathy-data/FGADR" "$REPO/data/FGADR" "$REPO/../FGADR-Seg-set" "$REPO/../Seg-set" "$REPO/../fgadr.csv"; do
        if [[ -e "$path" ]]; then export FGADR="$path"; break; fi
    done
fi
echo "Start $(date -Is) revision ${REVISION:-local} previous $base output $out"
echo "FGADR input: ${FGADR:-pending_data}"
test -x "$py" || { echo "Set PYTHON to the workstation venv interpreter"; exit 1; }
"$py" -m unittest discover -s tests -p 'test_blur_*.py' -v
"$py" -u -m dr.blur_extension --base "$base" --out "$out" --device "${DEVICE:-cuda}" "$@"
echo "Report $out/summary.zip"

