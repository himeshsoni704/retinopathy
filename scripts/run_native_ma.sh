#!/usr/bin/env bash
# Existing completed study, legacy MA checkpoint, annotation CSV, and optional held-out cohorts.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${STUDY:?Set STUDY to the completed study directory containing development.csv}"
: "${ANNOTATIONS:?Set ANNOTATIONS to the exact specialist annotations used previously}"
: "${DEDICATED:?Set DEDICATED to the failed dedicated MA specialist.pt}"
py="${PYTHON:-python}"
device="${DEVICE:-cuda}"
batch="${MA_BATCH:-4}"
run="${RUN_DIR:-$PWD/runs/native-ma-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$(dirname "$run")"
mkdir "$run"
exec > >(tee -a "$run/service.log") 2>&1
echo "Run: $run"
common=(--study "$STUDY" --annotations "$ANNOTATIONS" --device "$device" --batch "$batch" --seed "${MA_SEED:-11}")
"$py" -u -m dr.ma_study diagnose "${common[@]}" --dedicated "$DEDICATED" --out "$run/diagnostics"
"$py" -u -m dr.ma_study train "${common[@]}" --out "$run/training" --precision "${MA_PRECISION:-fp32}" --epochs "${MA_EPOCHS:-12}"
checkpoint="$run/training/specialist.pt"

lesions="${FRESH_LESIONS:-}"
if [[ -z "$lesions" && -n "${IDRID_ARCHIVE:-}" ]]; then
    "$py" -u -m dr.prepare_independent --idrid-only --idrid-archive "$IDRID_ARCHIVE" --out "$run/cohorts"
    lesions="$run/cohorts/idrid_test.csv"
fi
if [[ -n "$lesions" ]]; then
    "$py" -u -m dr.ma_study evaluate "${common[@]}" --dedicated "$DEDICATED" --checkpoint "$checkpoint" \
        --fresh-lesions "$lesions" --out "$run/lesion-test" --bootstrap "${MA_BOOTSTRAP:-1000}" \
        --blur-pairs "${MA_BLUR_PAIRS:-1}"
else
    echo "IDRiD or e-ophtha manifest is needed for independent lesion evaluation."
fi
if [[ -n "${FRESH_NATURAL:-}" ]]; then
    : "${lesions:?A fresh lesion manifest is required for the combined benchmark}"
    "$py" -u -m dr.ma_fusion --study "$STUDY" --annotations "$ANNOTATIONS" --device "$device" \
        --checkpoint "$checkpoint" --fresh-natural "$FRESH_NATURAL" --out "$run/fusion-test" --patch-batch "$batch"
    "$py" -u -m dr.paper_benchmark --study "$STUDY" --annotations "$ANNOTATIONS" --device "$device" \
        --ma-checkpoint "$checkpoint" --fresh-lesions "$lesions" --fresh-natural "$FRESH_NATURAL" \
        --all-specialists --pair-cap "${MA_REGIONAL_PAIRS:-2}" --out "$run/deferral-test"
else
    echo "A fresh natural manifest is needed for independent fusion and deferral reports."
fi
echo "Completed: $run"
