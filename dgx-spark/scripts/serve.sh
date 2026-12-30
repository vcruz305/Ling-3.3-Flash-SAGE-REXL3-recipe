#!/usr/bin/env bash
# Start rexl3-serve (REXL3 PR #295, engine/ling-3-3-flash) detached, serving $PACK_NAME at http://$HOST:$PORT/v1
# with the bundled dspark/ draft (--spec auto), prefix cache ON, and --allow-unvalidated-pack.
#   bash scripts/serve.sh                       default: VISION=1 SLOTS=1 at 262144 ctx (full VLM vision)
#   VISION=0 SLOTS=4 bash scripts/serve.sh      text-only (--no-vision), 4 concurrent slots with batched DSpark
#   DRY_RUN=1 bash scripts/serve.sh             print the exact env + command, start nothing
#   FOREGROUND=1 bash scripts/serve.sh          run attached
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"

die() { echo "SERVE FAIL: $*" >&2; exit 1; }

validate_settings() {
  [[ "$VISION" == 0 || "$VISION" == 1 ]] || die "VISION must be 0 (--no-vision, text-only) or 1 (default, VLM vision) (got $VISION)"
  [[ "$SLOTS" =~ ^[0-9]+$ && "$SLOTS" -ge 1 ]] || die "SLOTS must be a positive integer (got $SLOTS)"
  [[ "$MAX_MODEL_LEN" =~ ^[0-9]+$ && "$MAX_MODEL_LEN" -ge 1024 ]] || die "MAX_MODEL_LEN must be >= 1024 (got $MAX_MODEL_LEN)"
  if [[ "$VISION" == 1 && "$SLOTS" -gt 1 ]]; then
    die "VISION=1 with SLOTS=$SLOTS exceeds 1x DGX Spark memory; use VISION=0 SLOTS=$SLOTS for multi-slot text-only serving, or SLOTS=1 for VLM vision"
  fi
  if (( MAX_MODEL_LEN > 262144 && SLOTS > 1 )); then
    die "MAX_MODEL_LEN=$MAX_MODEL_LEN with SLOTS=$SLOTS exceeds 1x DGX Spark memory; use SLOTS=1 for >262K context"
  fi
  if [[ "$KV_TOKENS" != "auto" ]]; then
    [[ "$KV_TOKENS" =~ ^[0-9]+$ && "$KV_TOKENS" -ge 1024 ]] || die "KV_TOKENS must be 'auto' or an integer >= 1024 (got $KV_TOKENS)"
  fi
  if [[ "$PREFILL_CHUNK" != "auto" ]]; then
    [[ "$PREFILL_CHUNK" =~ ^[0-9]+$ && "$PREFILL_CHUNK" -ge 512 && "$PREFILL_CHUNK" -le 4096 ]] \
      || die "PREFILL_CHUNK must be 'auto' or 512..4096 (got $PREFILL_CHUNK)"
  fi
  case "$SPEC_MODE" in auto|mtp|copy|none) ;; *) die "bad SPEC_MODE=$SPEC_MODE (auto, mtp, copy, or none)" ;; esac
  case "$DEFAULT_THINKING" in off|template) ;; *) die "bad DEFAULT_THINKING=$DEFAULT_THINKING (off or template)" ;; esac
  case "$PREFIX_CACHE" in on|off|pool) ;; *) die "bad PREFIX_CACHE=$PREFIX_CACHE (on, off, or pool)" ;; esac
  case "$NVFP4_PREFILL" in 0|1) ;; *) die "bad NVFP4_PREFILL=$NVFP4_PREFILL (0 or 1)" ;; esac
  [[ "$REQUEST_TIMEOUT" =~ ^[0-9]+$ ]] || die "REQUEST_TIMEOUT must be an integer number of seconds (got $REQUEST_TIMEOUT)"
  [[ "$QUEUE_TIMEOUT" =~ ^[0-9]+$ ]] || die "QUEUE_TIMEOUT must be an integer number of seconds (got $QUEUE_TIMEOUT)"
}
validate_settings

SERVED_MODEL="$(basename "$MODEL_DIR")"

CMD=(
  "$REXL3_BIN"
  --model "$MODEL_DIR"
  --served-model-name "$SERVED_MODEL"
  --host "$HOST"
  --port "$PORT"
  --slots "$SLOTS"
  --max-model-len "$MAX_MODEL_LEN"
  --spec "$SPEC_MODE"
  --default-thinking "$DEFAULT_THINKING"
  --prefix-cache "$PREFIX_CACHE"
  --request-timeout "$REQUEST_TIMEOUT"
  --queue-timeout "$QUEUE_TIMEOUT"
  --allow-unvalidated-pack
)

if [[ "$VISION" == 0 ]]; then
  CMD+=(--no-vision)
fi
if [[ "$KV_TOKENS" != "auto" ]]; then
  CMD+=(--kv-tokens "$KV_TOKENS")
fi
if [[ "$PREFILL_CHUNK" != "auto" ]]; then
  CMD+=(--prefill-chunk "$PREFILL_CHUNK")
fi

ENV_ARGS=()
if [[ "$NVFP4_PREFILL" == 1 ]]; then
  ENV_ARGS+=("REXL3_LING_FMOE_PREFILL_NVFP4=1")
fi

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  echo "# runtime: REXL3 PR #$REXL3_PR_NUMBER @ $REXL3_COMMIT_SHORT ($REXL3_BIN)"
  echo "# pack: $PACK_NAME ($PACK_REPO @ $PACK_REV)"
  echo "# model: $MODEL_DIR"
  echo "# env: ${ENV_ARGS[*]+${ENV_ARGS[*]} }RECIPE_HOME=$RECIPE_HOME ulimit -n 65536"
  echo "# cmd: ${CMD[*]}"
  exit 0
fi

[[ -x "$REXL3_BIN" ]] || die "run scripts/setup.sh first ($REXL3_BIN not found)"
[[ -f "$MODEL_DIR/config.json" ]] || die "pack not found at $MODEL_DIR; run scripts/download_and_verify.sh"
if [[ -f "$RECIPE_HOME/.rexl3_commit" && "$(cat "$RECIPE_HOME/.rexl3_commit")" != "$REXL3_COMMIT" ]]; then
  die "runtime was installed for $(cat "$RECIPE_HOME/.rexl3_commit"), env.sh pins $REXL3_COMMIT; re-run scripts/setup.sh"
fi
if [[ -f "$RUN_DIR/server.pid" ]] && kill -0 "$(cat "$RUN_DIR/server.pid")" 2>/dev/null; then
  die "already running (pid $(cat "$RUN_DIR/server.pid")). Stop it first: bash scripts/guard.sh stop"
fi
if (exec 3<>"/dev/tcp/$HOST/$PORT") 2>/dev/null; then
  die "port $PORT on $HOST is in use by another process. Pick another: PORT=18097 bash scripts/serve.sh"
fi
verify_runtime

mkdir -p "$RUN_DIR"
rm -f "$RUN_DIR/server.pid" 2>/dev/null || true
echo "$SERVED_MODEL" > "$RUN_DIR/served_model"
echo "$MODEL_DIR" > "$RUN_DIR/served_model_dir"
echo "$PORT" > "$RUN_DIR/served_port"

ulimit -n 65536 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null || true

echo "serving $PACK_NAME on http://$HOST:$PORT/v1  ctx=$MAX_MODEL_LEN slots=$SLOTS vision=$VISION kv=$KV_TOKENS chunk=$PREFILL_CHUNK spec=$SPEC_MODE thinking=$DEFAULT_THINKING prefix-cache=$PREFIX_CACHE nvfp4-prefill=$NVFP4_PREFILL"
echo "env: ${ENV_ARGS[*]+${ENV_ARGS[*]} }"
echo "cmd: ${CMD[*]}"
if [[ "${FOREGROUND:-0}" == 1 ]]; then exec env ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} "${CMD[@]}"; fi
setsid nohup env ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} "${CMD[@]}" > "$RUN_DIR/server.log" 2>&1 < /dev/null 9>&- &
echo $! > "$RUN_DIR/server.pid"
echo "LAUNCHED pid $(cat "$RUN_DIR/server.pid"), log $RUN_DIR/server.log"
echo "Wait for it: bash scripts/guard.sh watch"
