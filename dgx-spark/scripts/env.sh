#!/usr/bin/env bash
# Pins, paths and settings for the Ling-3.3-Flash SAGE REXL3 recipe, DGX Spark folder.
# Sourced by every script. Installs nothing. Override any value by exporting it before a script runs.
#
# The pack revision and the engine commit are immutable pins. SHA256SUMS.1.60bpw decides what the files must be.

# --- runtime pins (REXL3 PR #295: engine/ling-3-3-flash) --------------------------------------
export REXL3_REPO_URL="${REXL3_REPO_URL:-https://github.com/REXL3/REXL3.git}"
export REXL3_PR_NUMBER="${REXL3_PR_NUMBER:-295}"
export REXL3_BRANCH="${REXL3_BRANCH:-engine/ling-3-3-flash}"
export REXL3_COMMIT="${REXL3_COMMIT:-4828c7d5081cceb1d8c70f50aec8027aa8ee44d3}"
export REXL3_COMMIT_SHORT="${REXL3_COMMIT:0:8}"
export REXL3_CUDA_ARCH="${REXL3_CUDA_ARCH:-sm_121a}"   # GB10 reports cuda_arch sm_121a
export RUST_TOOLCHAIN="${RUST_TOOLCHAIN:-1.89.0}"
export CUDA_TAG="${CUDA_TAG:-13.0}"
export CLEAN_BUILD_TARGET="${CLEAN_BUILD_TARGET:-1}"
export BUILD_MIN_FREE_GB="${BUILD_MIN_FREE_GB:-10}"

# --- target pack (single pack, bundled dspark/ draft inside) ----------------------------------
# Gated on Hugging Face (request access, then `hf auth login` or export HF_TOKEN).
export PACK_REPO="${PACK_REPO:-vcruz305/Ling-3.3-Flash-SAGE-REXL3-1.60bpw}"
export PACK_REV="${PACK_REV:-ddace83cbe200972958b1e091f594c5c657f579a}"
export PACK_NAME="${PACK_NAME:-Ling-3.3-Flash-SAGE-REXL3-1.60bpw}"
export SUMS_PACK="${SUMS_PACK:-SHA256SUMS.1.60bpw}"

# --- paths ------------------------------------------------------------------------------------
_RECIPE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export RECIPE_ROOT="${RECIPE_ROOT:-$_RECIPE_ROOT}"
export RECIPE_HOME="${RECIPE_HOME:-$HOME/ling33-flash-rexl3}"   # REXL3 binary, source build, run directory
export REXL3_BIN="${REXL3_BIN:-$RECIPE_HOME/bin/rexl3-serve}"    # verified PR #295 sm_121a binary
export REXL3_SRC_DIR="${REXL3_SRC_DIR:-$RECIPE_HOME/.deps/rexl3-src}"
export MODELS_DIR="${MODELS_DIR:-$HOME/models}"                  # the pack lives directly under this
export MODEL_DIR="${MODEL_DIR:-$MODELS_DIR/$PACK_NAME}"
export RUN_DIR="$RECIPE_HOME/run"

# --- CUDA / Rust toolchain --------------------------------------------------------------------
if [[ -z "${CUDA_HOME:-}" ]]; then
  for c in /usr/local/cuda-13.0 /usr/local/cuda-13.1 /usr/local/cuda; do
    [[ -x "$c/bin/nvcc" ]] && CUDA_HOME="$c" && break
  done
fi
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$HOME/.cargo/bin:$PATH"
unset PYTHONPATH   # tool shells sometimes export one for another environment

# --- serve settings (verified 1x DGX Spark defaults for Ling-3.3-Flash 1.60 bpw) --------------
export HOST="${HOST:-127.0.0.1}"                     # 127.0.0.2 if 127.0.0.1:PORT is already taken
export PORT="${PORT:-18096}"
export VISION="${VISION:-1}"                         # 1 = VLM vision on (default, pairs with SLOTS=1 at 262144 ctx);
                                                     # 0 = passes --no-vision for multi-slot text-only serving up to SLOTS=4
export SLOTS="${SLOTS:-1}"                           # 1 with VISION=1 at 262144 ctx; set VISION=0 SLOTS=4 for 4-way text-only
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
export KV_TOKENS="${KV_TOKENS:-auto}"                # auto, or an explicit token count (e.g. KV_TOKENS=286720 passes --kv-tokens)
export PREFILL_CHUNK="${PREFILL_CHUNK:-auto}"        # auto omits --prefill-chunk, or pass an explicit 512..4096
export SPEC_MODE="${SPEC_MODE:-auto}"                # auto, mtp, copy, none (uses the bundled dspark/ draft under auto)
export DEFAULT_THINKING="${DEFAULT_THINKING:-template}"  # template = Ling-3.3's native default (thinking on); off disables it
export PREFIX_CACHE="${PREFIX_CACHE:-on}"
export NVFP4_PREFILL="${NVFP4_PREFILL:-0}"           # opt-in 1 exports REXL3_LING_FMOE_PREFILL_NVFP4=1; default 0 keeps exact FP8 prefill
export REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-3600}"
export QUEUE_TIMEOUT="${QUEUE_TIMEOUT:-3600}"

# Curl for the server's API. The bearer header is added only when REXL3_API_KEY is set, and is never printed.
api_curl() {
  if [[ -n "${REXL3_API_KEY:-}" ]]; then curl -H "Authorization: Bearer $REXL3_API_KEY" "$@"; else curl "$@"; fi
}

# verify_runtime: the binary exists and reports the pinned PR #295 commit, an sm_121a CUDA arch
# (sm_121 also matches), and a real CUDA kernel hash (rejecting CPU-only stubs).
verify_runtime() {
  [[ -x "$REXL3_BIN" ]] || { echo "RUNTIME CHECK FAIL: $REXL3_BIN not found (run scripts/setup.sh)"; return 1; }
  local ver problems=() arch_base
  arch_base="${REXL3_CUDA_ARCH%a}"
  ver=$(CUDA_VISIBLE_DEVICES=-1 "$REXL3_BIN" --version 2>&1 || true)
  if ! grep -qF -- "$REXL3_COMMIT_SHORT" <<<"$ver"; then
    problems+=("version does not report commit $REXL3_COMMIT_SHORT")
  fi
  grep -Eq "cuda_arch[[:space:]]+${arch_base}a?([[:space:]]|$)" <<<"$ver" || problems+=("version does not report cuda_arch $REXL3_CUDA_ARCH")
  if grep -Eq 'nvcc[[:space:]]+none' <<<"$ver"; then problems+=("binary was built without nvcc (CPU-only stub)"); fi
  if grep -Eq 'kernel_hash[[:space:]]+none' <<<"$ver"; then problems+=("binary has no CUDA kernel_hash (CPU-only stub)"); fi
  if (( ${#problems[@]} )); then
    echo "RUNTIME CHECK FAIL"
    for p in "${problems[@]}"; do echo " - $p"; done
    echo " $ver"
    return 1
  fi
  echo "RUNTIME CHECK PASS: $(grep -m1 '^version' <<<"$ver" || head -n 1 <<<"$ver") ($(grep -m1 '^commit' <<<"$ver" | awk '{print $2}'))"
}
