#!/usr/bin/env bash
# Use the same inputs and RUN_DIR to resume. Extra arguments are forwarded.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

: "${RUN_DIR:?Set RUN_DIR for this run}"
: "${STUDY:?Set STUDY to the completed grading study directory}"
: "${ANNOTATIONS:?Set ANNOTATIONS to the registered biomarker CSV}"
: "${TEST_MANIFEST:?Set TEST_MANIFEST to the graded evaluation CSV}"
py="${PYTHON:-python}"
mkdir -p "$RUN_DIR"
exec 9>"$RUN_DIR/.lock"
flock -n 9 || { echo "This run is already active" >&2; exit 1; }
args=()
if [[ -n "${LESION_TEST:-}" ]]; then args+=(--lesion-test "$LESION_TEST"); fi
exec "$py" -u -m dr.shared_biomarker_study \
  --study "$STUDY" --annotations "$ANNOTATIONS" --test "$TEST_MANIFEST" \
  --out "$RUN_DIR" --device "${DEVICE:-cuda}" --precision "${PRECISION:-auto}" \
  "${args[@]}" "$@"
