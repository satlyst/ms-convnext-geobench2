#!/usr/bin/env bash
# Minimal job runner: runs the shell scripts dropped into $WORKSPACE/queue/*.sh, at most MAX_PAR at
# a time (default 6), each from this repository's root with the virtual environment active.
#     nohup bash tools/worker.sh > /dev/null 2>&1 &
#   queue/<job>.sh           waiting          logs/jobs/<job>.log   output of the job
#   queue/running/           in progress      logs/worker.log       start/finish events
#   queue/done|failed/       finished         logs/status.txt       refreshed every 15 s
# WORKSPACE defaults to the parent directory of this repository.
# Stop it with:  touch $WORKSPACE/queue/STOP     (running jobs are left to finish)
# Change slots:  echo 8 > $WORKSPACE/queue/MAX_PAR  (read every 15 s)
REPO="$(cd "$(dirname "$0")/.." && pwd)"; W="${WORKSPACE:-$(dirname "$REPO")}"; Q="$W/queue"; L="$W/logs"; MAX_PAR="${MAX_PAR:-6}"
mkdir -p "$Q/running" "$Q/done" "$Q/failed" "$L/jobs"
exec 9>"$Q/.lock"; flock -n 9 || { echo "worker already running"; exit 0; }
log() { echo "$(date '+%F %T') $*" >> "$L/worker.log"; }
log "worker started pid $$ max_par $MAX_PAR host $(hostname)"
. "$W/.venv/bin/activate"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

run_job() {
  local f="$1" n; n=$(basename "$f" .sh)
  mv "$f" "$Q/running/$n.sh" || return
  log "start $n"
  ( exec 9>&-   # jobs must not hold the worker lock, or a restarted worker cannot start
    cd "$REPO" && bash "$Q/running/$n.sh" > "$L/jobs/$n.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then mv "$Q/running/$n.sh" "$Q/done/"; else mv "$Q/running/$n.sh" "$Q/failed/"; fi
    echo "$(date '+%F %T') finish $n rc=$rc" >> "$L/worker.log" ) &
}

while [ ! -e "$Q/STOP" ]; do
  # slots can be changed while running: echo 8 > queue/MAX_PAR
  [ -f "$Q/MAX_PAR" ] && n=$(tr -cd '0-9' < "$Q/MAX_PAR") && [ -n "$n" ] && MAX_PAR=$n
  running=$(ls "$Q/running" 2>/dev/null | wc -l)
  for f in $(ls "$Q"/*.sh 2>/dev/null | sort); do
    [ "$running" -ge "$MAX_PAR" ] && break
    run_job "$f"; running=$((running + 1)); sleep 2
  done
  { echo "updated: $(date '+%F %T')   worker pid $$   max_par $MAX_PAR"
    echo "running: $(ls "$Q/running" | tr '\n' ' ')"
    echo "queued:  $(ls "$Q"/*.sh 2>/dev/null | xargs -r -n1 basename | tr '\n' ' ')"
    echo "done: $(ls "$Q/done" | wc -l)   failed: $(ls "$Q/failed" | wc -l)   load: $(cut -d' ' -f1-3 /proc/loadavg)"
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
    echo "cores: $(nproc)   cpu in use: $(top -bn1 | awk 'NR>7{c+=$9} END{printf "%.1f", c/100}') cores   mem available: $(bash "$REPO/tools/memfree.sh") GiB"
  } > "$L/status.txt.tmp" && mv "$L/status.txt.tmp" "$L/status.txt"
  sleep 15
done
log "worker stopped (STOP file)"; rm -f "$Q/STOP"
