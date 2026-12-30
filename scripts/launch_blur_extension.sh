#!/usr/bin/env bash
# Run inside the workstation repository after fetching the revision.
set -euo pipefail
export REPO="$(git rev-parse --show-toplevel)"
cd "$REPO"
export REVISION="$(git rev-parse --verify "${REVISION:-FETCH_HEAD}^{commit}")"
export RUN_DIR="${RUN_DIR:-$REPO/runs/blur-extension-v1}"
export PYTHON="${PYTHON:-$HOME/Downloads/.venv/bin/python}"
export BASE_RUN="${BASE_RUN:-$REPO/runs/blur-replication-full-v1}"
test -x "$PYTHON" || { echo "Missing Python at $PYTHON"; exit 1; }
test -f "$BASE_RUN/status.json" || { echo "Missing previous run $BASE_RUN"; exit 1; }
mkdir -p "$RUN_DIR"
if ! flock -n "$RUN_DIR/.lock" true; then
    echo "Already running. Latest log $RUN_DIR/service.log"
    exit 0
fi
src="$(mktemp -d)"
git archive "$REVISION" | tar -xf - -C "$src"
log="$RUN_DIR/service.log"
nohup setsid bash "$src/scripts/run_blur_extension.sh" >>"$log" 2>&1 </dev/null &
echo "Launcher PID $!  Revision $REVISION"
echo "Results $RUN_DIR"
echo "Monitor with tail -n 35 -F '$log'"

