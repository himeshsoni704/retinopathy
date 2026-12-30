#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root="${REPO:-$PWD}"
py="${PYTHON:-$HOME/Downloads/.venv/bin/python}"
run="${SOURCE_RUN:-$root/runs/deferral-retry-20261129-182905}"
job="$root/runs/deepdrid-visibility-full-s11-20261128-213921"
study="${STUDY:-$job/study}"
variants="${VARIANTS:-$job/red-ablation-20261129-135030}"
out="${RUN_DIR:-$root/runs/blur-validation-v1}"
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || { echo 'Validation already running in this directory.'; exit 1; }
trap 'echo "FAILED at line $LINENO. See preceding error. No training was launched."' ERR
echo "Starting $(date -Is) | results $out"
test -x "$py" || { echo "Missing interpreter $py. Set PYTHON."; exit 1; }
"$py" -m unittest discover -s tests -p 'test_blur_*.py' -v
extra=()
if [[ -n "${MANIFEST:-}" ]]; then extra+=(--manifest "$MANIFEST"); fi
"$py" -u -m dr.blur_validation --root "$root" --run "$run" --out "$out" \
    --study "$study" --variants "$variants" --device "${DEVICE:-cuda}" "${extra[@]}" "$@"
