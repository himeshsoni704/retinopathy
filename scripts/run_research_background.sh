#!/usr/bin/env bash
# Launch once, or resume the same output directory with the same arguments.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
py="${PYTHON:-$HOME/Downloads/.venv/bin/python}"
source_run="${SOURCE_RUN:-$HOME/Downloads/retinopathy/runs/shared-biomarker-s11}"
run_dir="${RUN_DIR:-$HOME/Downloads/retinopathy/runs/observability-unet-v1}"
wait_gpu="${WAIT_GPU:-1}"

if [[ "${1:-}" == "--worker" ]]; then
  shift
  printf '%s\n' "$$" > "$run_dir/pid"
  trap 'status=$?; printf "%s\n" "$status" > "$run_dir/exit_code"' EXIT
  cd "$repo"
  # Do not compete with the previously running Inria Python jobs.
  if [[ "$wait_gpu" == "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    while :; do
      query="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" || exit 1
      busy=0
      while read -r pid; do
        [[ "$pid" =~ ^[0-9]+$ ]] || continue
        command_line="$(ps -p "$pid" -o args= || true)"
        if [[ "$command_line" =~ python|torchrun ]]; then busy=1; fi
      done <<< "$query"
      [[ "$busy" == "0" ]] && break
      printf '%s Waiting for existing GPU Python jobs to finish\n' "$(date -Is)"
      sleep 30
    done
  fi
  "$py" -u -m dr.research_suite --source-run "$source_run" --out "$run_dir" "$@"
  exit 0
fi

[[ -x "$py" ]] || { echo "Python unavailable: $py" >&2; exit 1; }
[[ -f "$source_run/provenance.json" ]] || { echo "Source run provenance missing: $source_run" >&2; exit 1; }
mkdir -p "$run_dir"
exec 9>"$run_dir/launcher.lock"
flock -n 9 || { echo "This suite is already active: $run_dir" >&2; exit 1; }
export PYTHON="$py" SOURCE_RUN="$source_run" RUN_DIR="$run_dir" WAIT_GPU="$wait_gpu"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
rm -f "$run_dir/exit_code"
nohup bash "$repo/scripts/run_research_background.sh" --worker "$@" </dev/null >>"$run_dir/service.log" 2>&1 &
worker=$!
printf '%s\n' "$worker" > "$run_dir/pid"
printf 'Started PID %s\nRun: %s\nLog: %s/service.log\n' "$worker" "$run_dir" "$run_dir"
