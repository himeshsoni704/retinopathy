#!/usr/bin/env bash
# Evidence-gated blur paper workplan. GPU-heavy stages are queued sequentially.
set -Eeuo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
PYTHON="${PYTHON:-$HOME/Downloads/.venv/bin/python}"

BASE_RUN="${BASE_RUN:-$ROOT/runs/blur-replication-audit-v2}"
EXT_RUN="${EXT_RUN:-$ROOT/runs/blur-extension-audit-v2}"
SOURCE_RUN="${SOURCE_RUN:-$ROOT/runs/deferral-retry-20261129-182905}"
STUDY="${STUDY:-$ROOT/runs/deepdrid-visibility-full-s11-20261128-213921/study}"
VARIANTS="${VARIANTS:-$ROOT/runs/deepdrid-visibility-full-s11-20261128-213921/red-ablation-20261129-135030}"
VALIDATION_RUN="${VALIDATION_RUN:-$ROOT/runs/blur-validation-final-v2}"
CLINICAL_OUT="${CLINICAL_OUT:-$ROOT/runs/clinical-impact-v1}"
STAT_OUT="${STAT_OUT:-$ROOT/runs/blur-statistical-reconciliation-v1}"

if [[ ! -f "$STUDY/winners.json" ]]; then
  mapfile -t study_winners < <(find "$ROOT/runs" -type f -name winners.json -path '*/study/*' 2>/dev/null | sort)
  if [[ "${#study_winners[@]}" -eq 1 ]]; then
    STUDY="$(dirname "${study_winners[0]}")"
    echo "Using unique recovered study metadata at $STUDY"
  elif [[ "${#study_winners[@]}" -gt 1 ]]; then
    echo "Multiple study backups found; set STUDY explicitly:"
    printf '  %s\n' "${study_winners[@]}"
  fi
fi

PLAN="$ROOT/runs/final-blur-workplan"
mkdir -p "$PLAN"
exec 9>"$PLAN/.lock"
flock -n 9 || { echo "Workplan already running. See $PLAN/runner.log"; exit 1; }

RUN_LOG="$PLAN/runner.log"
exec > >(tee -a "$RUN_LOG") 2>&1
echo "===== FINAL BLUR WORKPLAN START $(date -Is) ====="
printf '%s\n' "running" > "$PLAN/runner.status"

mark() {
  printf '%s\n' "$2" > "$PLAN/$1.status"
  echo "[$(date -Is)] $1 => $2"
}

run_stage() {
  local name="$1"; shift
  local log="$PLAN/$name.log"
  echo "----- START $name $(date -Is) -----"
  mark "$name" "running"
  set +e
  "$@" >"$log" 2>&1
  local rc=$?
  set -e
  printf '%s\n' "$rc" > "$PLAN/$name.exitcode"
  if [[ "$rc" -eq 0 ]]; then mark "$name" "command_finished"
  else
    mark "$name" "failed_exit_$rc"
    echo "----- $name FAILED; continuing where possible -----"
    tail -n 35 "$log" || true
  fi
  echo "----- END $name $(date -Is) -----"
  return 0
}

test -x "$PYTHON" || { echo "Missing Python: $PYTHON"; exit 2; }
echo "Preflight: compileall and blur regression tests"
if ! "$PYTHON" -m compileall -q dr; then mark preflight failed_compile; exit 3; fi
if ! "$PYTHON" -m unittest discover -s tests -p 'test_blur_*.py' -v >"$PLAN/preflight.log" 2>&1; then
  mark preflight failed_tests
  tail -n 80 "$PLAN/preflight.log"
  exit 4
fi
mark preflight passed

if pgrep -af '[p]ython.*-m dr[.]blur_extension' >/dev/null ||
   pgrep -af '[p]ython.*-m dr[.]blur_validation' >/dev/null; then
  echo "An existing blur extension/validation Python process is running."
  echo "Do not start a second GPU job. Inspect it with: pgrep -af 'dr[.]blur_(extension|validation)'"
  exit 7
fi

if [[ ! -f "$BASE_RUN/status.json" ]]; then
  mark stage1_base blocked_missing_base_status
  echo "Missing corrected replication status: $BASE_RUN/status.json"
  exit 5
fi
if ! "$PYTHON" - "$BASE_RUN/status.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
raise SystemExit(0 if d.get("completed") is True else 1)
PY
then
  mark stage1_base blocked_base_not_completed
  echo "Corrected base run is not complete; stopping before test extension."
  exit 6
fi
mark stage1_base complete_existing

if [[ -z "${FGADR:-}" ]]; then
  for candidate in "$ROOT/../FGADR" "$ROOT/../retinopathy-data/FGADR" \
    "$ROOT/data/FGADR" "$ROOT/../FGADR-Seg-set" "$ROOT/../Seg-set" \
    "$HOME/Downloads/FGADR" "$HOME/Downloads/retinopathy-data/FGADR"; do
    if [[ -e "$candidate" ]]; then FGADR="$candidate"; break; fi
  done
fi

ext_cmd=("$PYTHON" -u -m dr.blur_extension --root "$ROOT" --base "$BASE_RUN" \
  --out "$EXT_RUN" --device cuda)
if [[ -n "${FGADR:-}" ]]; then
  ext_cmd+=(--fgadr "$FGADR")
  echo "FGADR input: $FGADR"
else
  echo "FGADR not found; Stage 3 will remain pending_data."
fi
run_stage stage1_stage3_extension "${ext_cmd[@]}"

# Stage 6: statistical reconciliation from the preserved lesion-level CSVs.
if [[ -f "$EXT_RUN/status.json" ]] && "$PYTHON" - "$EXT_RUN/status.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
raise SystemExit(0 if d.get("radius")=="complete" and d.get("idrid")=="complete" else 1)
PY
then
  run_stage stage6_statistical_reconciliation "$PYTHON" scripts/audit_blur_reconciliation.py \
    --root "$ROOT" --extension "$EXT_RUN" --out "$STAT_OUT" --draws 10000 --overwrite
else
  mark stage6_statistical_reconciliation blocked_incomplete_idrid_outputs
fi

# Stage 2: exact checkpoint hash and archived replay. Never substitute weights.
if [[ -f "$SOURCE_RUN/paired_views.csv" && -f "$SOURCE_RUN/protocol.json" \
   && -f "$SOURCE_RUN/clean_by_image.csv" && -f "$STUDY/winners.json" \
   && -f "$STUDY/config.json" && -f "$STUDY/red-r18-late.pt" ]]; then
  validation_cmd=("$PYTHON" -u -m dr.blur_validation
    --root "$ROOT" --run "$SOURCE_RUN" --out "$VALIDATION_RUN"
    --study "$STUDY" --variants "$VARIANTS" --device cuda)
  if [[ -n "${MANIFEST:-}" ]]; then validation_cmd+=(--manifest "$MANIFEST"); fi
  run_stage stage2_primary_detector "${validation_cmd[@]}"
else
  mark stage2_primary_detector blocked_missing_original_resnet18_checkpoint_or_inputs
  cat > "$PLAN/stage2_primary_detector.log" <<EOF
Required for primary ResNet-18 verification:
SOURCE_RUN=$SOURCE_RUN (paired_views.csv, protocol.json, clean_by_image.csv)
STUDY=$STUDY (winners.json, config.json and exact hash-matching red-r18-late.pt)
Expected checkpoint SHA256: 6ac68d1bb6328d964c526180454a40c190239ebabaa155867791c796d94eb9a5
VARIANTS=$VARIANTS (optional A-D checkpoints; absent variants yield partial scope)
EOF
fi

# Stage 4 remains gated; the separate attention study is not a drop-in grader endpoint.
if [[ -f "$CLINICAL_OUT/status.json" ]]; then
  mark stage4_clinical outputs_present_check_status_json
else
  mark stage4_clinical blocked_requires_frozen_grader_and_labelled_natural_cohort
  cat > "$PLAN/stage4_clinical.REQUIRED.txt" <<EOF
Required before clinical-impact analysis:
1) Frozen whole-image DR grading checkpoint and architecture/preprocessing metadata.
2) Independent labelled natural-image manifest with patient IDs and referral labels.
3) Predeclared grading/referral thresholds and perturbation protocol.
4) Validated evaluator writing paired predictions, denominators, cluster intervals and $CLINICAL_OUT/status.json.
Lesion-retention loss alone is not a clinical grading or referral endpoint.
EOF
fi

mark stage5_manuscript waiting_for_verified_results_and_claim_scope
printf '%s\n' "finished" > "$PLAN/runner.status"
echo "===== WORKPLAN COMMANDS FINISHED $(date -Is) ====="
echo "Check: bash scripts/check_final_blur_workplan.sh"
