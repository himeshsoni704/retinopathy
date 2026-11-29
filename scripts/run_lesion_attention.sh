#!/usr/bin/env bash
# Start or resume the same run by reusing RUN_DIR and exactly the same configuration.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode="${1:-pilot}"
stage="${2:-all}"
: "${RUN_DIR:?Set a fixed RUN_DIR for resume}"
: "${STUDY:?Set the completed biomarker study directory}"
: "${ANNOTATIONS:?Set the registered specialist annotation CSV}"
py="${PYTHON:-python}"
device="${DEVICE:-cuda}"
mkdir -p "$RUN_DIR"
exec 9>"$RUN_DIR/.lock"
flock -n 9 || { echo "This run is already active" >&2; exit 1; }
checkpoint="${NATIVE_MA:-}"
if [[ -z "$checkpoint" ]]; then
  # A fresh sweep only runs when explicitly requested by leaving NATIVE_MA unset.
  checkpoint="$RUN_DIR/native-training/specialist.pt"
  if [[ ! -s "$(dirname "$checkpoint")/run.json" ]]; then
    "$py" -u -m dr.ma_study train --study "$STUDY" --annotations "$ANNOTATIONS"       --device "$device" --batch "${PATCH_BATCH:-2}" --seed 11 --epochs "${MA_EPOCHS:-12}"       --precision "${MA_PRECISION:-fp32}" --resume --out "$RUN_DIR/native-training"
  fi
fi

case "$mode" in
  pilot) seeds=(11 17 29); default_epochs=12; default_bootstrap=500; default_pair_cap=1; cohort=historical ;;
  full) seeds=(11 17 29 43 61); default_epochs=24; default_bootstrap=2000; default_pair_cap=3; cohort=untouched ;;
  *) echo "Use pilot or full" >&2; exit 2 ;;
esac
extra=()
if [[ "$device" == cuda ]]; then extra+=(--amp); fi
if [[ -n "${GRADE_LEDGER:-}" ]]; then extra+=(--grade-ledger "$GRADE_LEDGER"); fi
if [[ "$mode" == full ]]; then
  : "${GRADE_LEDGER:?Full study requires verified paired IDRiD grading labels}"
  extra+=(--require-grade-linkage)
fi
if [[ "$stage" == evaluate || "$stage" == all ]]; then
  : "${TEST_MANIFEST:?Explicitly set a labelled test manifest}"
  extra+=(--test "$TEST_MANIFEST" --cohort "$cohort")
  if [[ -n "${CONFIRM_LESIONS:-}" || -n "${CONFIRM_GRADES:-}" ]]; then
    : "${CONFIRM_LESIONS:?Set confirmation lesion mask manifest}"
    : "${CONFIRM_GRADES:?Set confirmation grade manifest}"
    extra+=(--confirm-lesions "$CONFIRM_LESIONS" --confirm-grades "$CONFIRM_GRADES")
  fi
  if [[ "$mode" == full ]]; then
    : "${COHORT_PROVENANCE:?Provide a file describing external independence and ascertainment}"
    : "${PRIOR_MANIFESTS:?Provide colon-separated previously analysed cohort manifests}"
    extra+=(--cohort-provenance "$COHORT_PROVENANCE")
    IFS=: read -r -a exclusions <<< "$PRIOR_MANIFESTS"
    for path in "${exclusions[@]}"; do extra+=(--exclude-manifest "$path"); done
  fi
fi

if [[ "${RUN_LESION_TEST:-0}" == 1 && ! -e "$RUN_DIR/lesion-test/complete" ]]; then
  : "${IDRID_ARCHIVE:?Set the IDRiD segmentation archive}"
  : "${DEDICATED_MA:?Set the dedicated MA-only R18 checkpoint}"
  : "${R18_UNET:?Set the R18 U-Net checkpoint}"
  candidate=$(mktemp -d "$RUN_DIR/lesion-attempt-XXXXXXXX")
  "$py" -u -m dr.prepare_independent --idrid-only --idrid-archive "$IDRID_ARCHIVE"     --out "$candidate/cohort"
  "$py" -u -m dr.ma_study evaluate --study "$STUDY" --annotations "$ANNOTATIONS"     --checkpoint "$checkpoint" --dedicated "$DEDICATED_MA" --unet "$R18_UNET"     --fresh-lesions "$candidate/cohort/idrid_test.csv" --device "$device" --batch "${PATCH_BATCH:-2}"     --blur-pairs "${LESION_BLUR_PAIRS:-1}" --blur-budget "${MA_BUDGET:-1}"     --bootstrap "${BOOTSTRAP:-$default_bootstrap}" --out "$candidate/reports"
  touch "$candidate/reports/complete"
  mv "$candidate/reports" "$RUN_DIR/lesion-test"
fi

"$py" -u -m dr.attention_study "$stage" --study "$STUDY" --annotations "$ANNOTATIONS"   --native "$checkpoint" --out "$RUN_DIR/reliability" --device "$device" --seeds "${seeds[@]}"   --epochs "${ATTENTION_EPOCHS:-$default_epochs}" --bootstrap "${BOOTSTRAP:-$default_bootstrap}"   --patch-batch "${PATCH_BATCH:-2}" --batch "${ATTENTION_BATCH:-4}"   --pair-cap "${PAIR_CAP:-$default_pair_cap}" --ma-budget "${MA_BUDGET:-1}" "${extra[@]}"
