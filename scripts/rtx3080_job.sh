#!/usr/bin/env bash
# Run inside tmux. One local GPU job at a time. Logs stay ignored.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(git branch --show-current) == rtx3080 ]] || { echo 'Expected rtx3080' >&2; exit 1; }
[[ $# -ge 2 && "$1" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Usage: bash scripts/rtx3080_job.sh LABEL COMMAND [ARGS...]' >&2; exit 2; }
label="$1"
shift
source .venv-3080/bin/activate
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
root=results/rtx3080/jobs
mkdir -p "$root"
exec 9>"$root/gpu.lock"
flock -n 9 || { echo 'A 3080 job holds the lock' >&2; exit 1; }
log="$root/$(date -u +%Y%m%dT%H%M%SZ)-$$-$label"
mkdir "$log"
echo "$log"
printf '%s\n' "$(git rev-parse HEAD)" > "$log/head"
date -u +%FT%TZ > "$log/start"
monitor=''
finish() {
    rc=$?
    trap - EXIT
    if [[ -n "$monitor" ]]; then
        kill "$monitor" 2>/dev/null || true
        wait "$monitor" 2>/dev/null || true
    fi
    date -u +%FT%TZ > "$log/end"
    echo "$rc" > "$log/exit.tmp"
    mv "$log/exit.tmp" "$log/exit"
    exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.used,utilization.gpu,pstate --format=csv -l 5 >"$log/gpu.csv" 2>"$log/monitor.log" 9>&- &
monitor=$!
"$@" > "$log/console.log" 2>&1
