#!/usr/bin/env bash
# All-in-one run: setup -> download_and_verify -> serve -> guard watch -> smoke, then an optional bench.
#   RUN_BENCH=1 GREEDY=1 bash scripts/run.sh
#   VISION=0 SLOTS=4 RUN_BENCH=1 bash scripts/run.sh     text-only multi-slot run
# Every stage is a script of its own and can run alone. The run stops at the first failing stage.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
mkdir -p "$RUN_DIR"

if command -v flock >/dev/null 2>&1; then
  exec 9>"$RECIPE_HOME/.gpu.lock"
  flock -n 9 || { echo "RUN FAIL: another run holds $RECIPE_HOME/.gpu.lock" >&2; exit 1; }
else
  echo "NOTE: flock not found; no GPU lock taken" >&2
fi

stage() { echo; echo "== $* =="; }
stage "1/5 setup";             bash "$HERE/setup.sh"
stage "2/5 download + verify"; bash "$HERE/download_and_verify.sh"
stage "3/5 serve";             bash "$HERE/serve.sh"
stage "4/5 guard watch";       bash "$HERE/guard.sh" watch
stage "5/5 smoke";             bash "$HERE/smoke.sh"

if [[ "${RUN_BENCH:-0}" == 1 ]]; then
  stage "bench: single stream"
  python3 "$HERE/bench.py" --model "$PACK_NAME" --json "$RUN_DIR/bench.json"
  if (( SLOTS >= 4 )); then
    stage "bench: C=1,2,4 concurrent streams"
    python3 "$HERE/bench_concurrency.py" --model "$PACK_NAME" --levels 1 2 4 --tag "1.60bpw"
  else
    echo; echo "NOTE: concurrency bench skipped: it needs SLOTS >= 4 (currently $SLOTS)."
  fi
fi
echo; echo "RUN COMPLETE: $PACK_NAME"
