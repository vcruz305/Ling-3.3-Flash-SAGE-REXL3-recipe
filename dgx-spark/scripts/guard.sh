#!/usr/bin/env bash
# Status and lifecycle of the server this recipe started.
#   bash scripts/guard.sh status   one snapshot: process, endpoint, GPU/memory, log tail
#   bash scripts/guard.sh watch    poll until this PID is alive AND /v1/models serves the expected model,
#                                  the process dies, or MAX_MIN (default 20) passes
#   bash scripts/guard.sh stop     stop the server this recipe started
# Only the PID in server.pid is ever signalled (SIGTERM, then SIGKILL after 30 s), and only after its
# command line is verified against the model directory recorded at start. Nothing is matched by port
# or by process name; pkill/fuser are never used.
set -uo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
MODE="${1:-status}"
PIDFILE="$RUN_DIR/server.pid"
pid=$(cat "$PIDFILE" 2>/dev/null || true)
EXPECTED_MODEL=$(cat "$RUN_DIR/served_model" 2>/dev/null || echo "$PACK_NAME")
EXPECTED_MODEL_DIR=$(cat "$RUN_DIR/served_model_dir" 2>/dev/null || echo "$MODEL_DIR")
EXPECTED_PORT=$(cat "$RUN_DIR/served_port" 2>/dev/null || echo "$PORT")
API_BASE="http://$HOST:$EXPECTED_PORT"

alive() { [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null && [[ "$(ps -o stat= -p "$pid" 2>/dev/null | cut -c1)" != Z ]]; }
is_ours() { [[ -n "$pid" ]] && ps -o args= -p "$pid" 2>/dev/null | grep -qF -- "$EXPECTED_MODEL_DIR"; }
health() { api_curl -s -m 5 -o /dev/null -w '%{http_code}' "$API_BASE/health" 2>/dev/null || true; }
endpoint() { api_curl -s -m 5 -o /dev/null -w '%{http_code}' "$API_BASE/v1/models" 2>/dev/null || true; }
serves_model() { api_curl -s -m 5 "$API_BASE/v1/models" 2>/dev/null | grep -qF -- "\"$EXPECTED_MODEL\""; }

snapshot() {
  echo "date: $(date -Is 2>/dev/null || date)"
  if alive && is_ours; then echo "process: running (pid $pid)"
  elif alive; then echo "process: pid $pid is alive but not this recipe's server"
  else echo "process: not running"; fi
  echo "expected_model: $EXPECTED_MODEL"
  echo "health: $(health) ($API_BASE/health)"
  echo "endpoint: $(endpoint) ($API_BASE/v1/models)"
  if [[ "$(endpoint)" == 200 ]]; then
    if serves_model; then echo "serving_model: yes"; else echo "serving_model: no"; fi
  fi
  local smi
  smi=$(command -v nvidia-smi || true)
  if [[ -n "$smi" ]]; then "$smi" --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null | sed 's/^/gpu: /'; fi
  awk '/MemAvailable|SwapFree/ {printf "%s %.1f GiB\n", $1, $2 / 1048576}' /proc/meminfo 2>/dev/null | sed 's/^/mem: /'
  echo "log_tail:"
  tail -n 5 "$RUN_DIR/server.log" 2>/dev/null | cut -c1-200
  true
}

case "$MODE" in
  status) snapshot ;;
  stop)
    if alive && is_ours; then
      if [[ "$(endpoint)" == 200 ]] && ! serves_model; then
        echo "pid $pid answers on $API_BASE but does not serve $EXPECTED_MODEL; not signalling it"
        exit 1
      fi
      kill -TERM "$pid" 2>/dev/null || true
      for _ in $(seq 30); do alive || break; sleep 1; done
      if alive; then kill -KILL "$pid" 2>/dev/null || true; sleep 1; fi
      if alive; then echo "pid $pid still alive after SIGKILL"; exit 1; fi
      echo "stopped pid $pid"
    elif alive; then
      echo "pid $pid is not the server this recipe started (model path mismatch); not signalling it"
      exit 1
    else
      echo "not running"
    fi
    rm -f "$PIDFILE"
    if [[ "$(endpoint)" == 200 ]]; then echo "note: something still answers on $API_BASE; it is not this recipe's process, so it was left alone"; fi
    ;;
  watch)
    start=$(date +%s)
    while :; do
      el=$(( $(date +%s) - start ))
      if alive && is_ours && [[ "$(health)" == 200 ]] && [[ "$(endpoint)" == 200 ]] && serves_model; then
        echo "MILESTONE=SERVE_UP after ${el}s"; snapshot; exit 0
      fi
      if ! alive; then echo "MILESTONE=SERVE_DEAD after ${el}s"; snapshot; exit 1; fi
      if (( el > ${MAX_MIN:-20} * 60 )); then echo "MILESTONE=TIMEOUT after ${el}s"; snapshot; exit 1; fi
      sleep 3
    done
    ;;
  *) echo "usage: guard.sh status|watch|stop"; exit 2 ;;
esac
