#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
py="${PYTHON:-$HOME/Downloads/.venv/bin/python}"
run="${SOURCE_RUN:-$PWD/runs/shared-biomarker-s11}"
out="${RUN_DIR:-$PWD/runs/evidence-development-s11}"
pairs="${PAIR_CACHE:-$PWD/runs/lesion-attention-full-historical/reliability/cache/pairs/paired_views.csv}"
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || { echo 'This study is already running'; exit 1; }
test -f "$run/provenance.json"
# Analysis is independent of GPU training; errors stay visible and do not alter caches.
if [[ -f "$pairs" ]]; then
  if ! "$py" -u -m dr.evidence_linkage_audit --pairs "$pairs" --out "$out/linkage" --bootstrap 2000; then
    echo 'FAILED linkage audit: inspect this log; training diagnostics will still run.'
    touch "$out/linkage.failed"
  else
    rm -f "$out/linkage.failed" "$out/linkage.pending"
  fi
else
  echo "MISSING paired development cache: $pairs"
  echo 'No new grading-linkage evidence will be claimed. Set PAIR_CACHE to the verified development cache.'
  touch "$out/linkage.pending"
fi
"$py" -u -m dr.biomarker_learning_gate --run "$run" --out "$out/training" \
  --device cuda --steps "${OVERFIT_STEPS:-2000}" --epochs "${EPOCHS:-30}" --patience 8
if [[ -f "$out/linkage.failed" || -f "$out/linkage.pending" ]]; then
  echo 'Training finished; linkage is failed or pending. This is NOT a complete study.'
  exit 1
fi
echo "Development tests finished: $out. Independent confirmation remains pending."
