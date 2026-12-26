#!/usr/bin/env bash
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
PYTHON="${PYTHON:-$HOME/Downloads/.venv/bin/python}"
"$PYTHON" scripts/check_final_blur_workplan.py --root "$ROOT"

echo
echo "===== BASE REPLICATION ====="
for f in runs/blur-replication-audit-v2/status.json; do
  if [[ -f "$f" ]]; then cat "$f"; else echo "MISSING: $f"; fi
done

echo
echo "===== EXTENSION: IDRiD + FGADR + RADIUS ====="
for f in runs/blur-extension-audit-v2/status.json; do
  if [[ -f "$f" ]]; then cat "$f"; else echo "MISSING: $f"; fi
done

echo
echo "===== PRIMARY RESNET-18 VALIDATION ====="
for f in runs/blur-validation-final-v2/status.json runs/blur-validation-final-v2/settings.json; do
  if [[ -f "$f" ]]; then echo "--- $f"; cat "$f"; else echo "MISSING: $f"; fi
done

echo
echo "===== CLINICAL IMPACT ====="
if [[ -f runs/clinical-impact-v1/status.json ]]; then
  cat runs/clinical-impact-v1/status.json
else
  echo "NOT RUN: frozen grader, independent labelled natural-image cohort and evaluator are required."
fi

echo
echo "===== STATISTICAL RECONCILIATION ====="
for f in runs/blur-statistical-reconciliation-v1/audit.json \
         runs/blur-statistical-reconciliation-v1/primary_effects_adjusted.csv \
         runs/blur-statistical-reconciliation-v1/rule_pairwise_adjusted.csv \
         runs/blur-statistical-reconciliation-v1/test_operating_points.csv; do
  if [[ -f "$f" ]]; then echo "PRESENT: $f"; else echo "MISSING: $f"; fi
done
if [[ -f runs/blur-statistical-reconciliation-v1/audit.json ]]; then
  cat runs/blur-statistical-reconciliation-v1/audit.json
fi

echo
echo "===== WORKPLAN LOG TAIL ====="
tail -n 35 runs/final-blur-workplan/runner.log 2>/dev/null || true
