#!/usr/bin/env bash
# Rebuild the three locked IDRiD models with guarded dev-only thresholds,
# then run radius + matching-rule + degradation-family audits.
set -euo pipefail

REPO="$(git rev-parse --show-toplevel)"
cd "$REPO"
PYTHON="${PYTHON:-$HOME/Downloads/.venv/bin/python}"
BASE_RUN="${BASE_RUN:-$REPO/runs/blur-replication-audit-v2}"
EXT_RUN="${EXT_RUN:-$REPO/runs/blur-extension-audit-v2}"

test -x "$PYTHON" || { echo "Python executable not found: $PYTHON" >&2; exit 1; }
test -f "$REPO/runs/deferral-retry-20261129-182905/paired_views.csv" || {
  echo "Missing archived replication inputs under runs/deferral-retry-20261129-182905" >&2; exit 1;
}
test "$BASE_RUN" != "$EXT_RUN" || { echo "BASE_RUN and EXT_RUN must differ" >&2; exit 1; }

mkdir -p "$BASE_RUN" "$EXT_RUN"
export REPO REVISION
REVISION="$(git rev-parse HEAD)"
export RUN_DIR="$BASE_RUN"

echo "=== Preflight: syntax and blur unit tests ==="
"$PYTHON" -m compileall -q dr
"$PYTHON" -m unittest discover -s tests -p 'test_blur_*.py' -v

echo "=== Stage 1/2: retrain/recalibrate with non-degenerate dev thresholds ==="
echo "Revision: $REVISION"
echo "Base output: $BASE_RUN"
"$PYTHON" -m dr.blur_replication

test -f "$BASE_RUN/status.json" || { echo "Replication did not produce status.json" >&2; exit 1; }

echo "=== Stage 2/2: paired radius + matching-rule + degradation extension ==="
"$PYTHON" -m dr.blur_extension --root "$REPO" --base "$BASE_RUN" --out "$EXT_RUN" --device cuda

echo "AUDIT COMPLETE"
echo "Base outputs: $BASE_RUN"
echo "Extension outputs: $EXT_RUN"
echo "Summary archive: $EXT_RUN/summary.zip"
