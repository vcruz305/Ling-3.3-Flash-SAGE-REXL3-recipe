#!/usr/bin/env bash
# Build and install rexl3-serve from the pinned REXL3 PR #295 commit (engine/ling-3-3-flash)
# into $RECIPE_HOME/bin/rexl3-serve and verify its --version output (commit, sm_121a, real CUDA hash).
# Touches nothing outside $RECIPE_HOME. Safe to re-run.
#   bash scripts/setup.sh            fetch pinned PR #295 commit + build rexl3-serve (sm_121a)
#   bash scripts/setup.sh --check    verify an existing install only
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"

die() { echo "SETUP FAIL: $*" >&2; exit 1; }

if [[ "${1:-}" == "--check" ]]; then verify_runtime; exit; fi

mkdir -p "$RECIPE_HOME/bin" "$RUN_DIR"

if [[ -x "$REXL3_BIN" ]] && verify_runtime >/dev/null 2>&1; then
  verify_runtime
  echo "$REXL3_COMMIT" > "$RECIPE_HOME/.rexl3_commit"
  echo "SETUP DONE (already installed: PR #$REXL3_PR_NUMBER @ $REXL3_COMMIT_SHORT). Next: bash scripts/download_and_verify.sh"
  exit 0
fi

command -v git >/dev/null || die "git is required."
command -v sha256sum >/dev/null || die "sha256sum is required."
command -v cc >/dev/null || die "a C compiler is required (sudo apt install build-essential)."
command -v ar >/dev/null || die "ar (binutils) is required."
[[ -n "$CUDA_HOME" && -x "$CUDA_HOME/bin/nvcc" ]] || die "CUDA $CUDA_TAG toolkit not found at ${CUDA_HOME:-<unset>}."
command -v cargo >/dev/null || die "cargo not found (install Rust $RUST_TOOLCHAIN with rustup)."
command -v rustc >/dev/null || die "rustc not found (install Rust $RUST_TOOLCHAIN with rustup)."

CARGO_BIN="$(command -v cargo)"
RUSTC_BIN="$(command -v rustc)"
if command -v rustup >/dev/null 2>&1 && rustup toolchain list 2>/dev/null | grep -q "^$RUST_TOOLCHAIN"; then
  CARGO_BIN="$(rustup which --toolchain "$RUST_TOOLCHAIN" cargo)"
  RUSTC_BIN="$(rustup which --toolchain "$RUST_TOOLCHAIN" rustc)"
fi
rustc_ver=$("$RUSTC_BIN" --version 2>/dev/null | awk '{print $2}')
[[ "$rustc_ver" == 1.89.* ]] || die "rustc is '$rustc_ver', expected 1.89.x (install with: rustup toolchain install $RUST_TOOLCHAIN)."

free_gb=$(df -Pk "$RECIPE_HOME" | awk 'NR==2 {print int($4 / 1048576)}')
(( free_gb >= BUILD_MIN_FREE_GB )) || die "need at least ${BUILD_MIN_FREE_GB} GB free under $RECIPE_HOME for source build, have ${free_gb} GB"

mkdir -p "$REXL3_SRC_DIR"
if [[ ! -d "$REXL3_SRC_DIR/.git" ]]; then
  git -C "$REXL3_SRC_DIR" init -q
  git -C "$REXL3_SRC_DIR" remote add origin "$REXL3_REPO_URL"
else
  git -C "$REXL3_SRC_DIR" remote set-url origin "$REXL3_REPO_URL"
fi

if [[ "$(git -C "$REXL3_SRC_DIR" rev-parse --verify HEAD 2>/dev/null || true)" != "$REXL3_COMMIT" ]]; then
  echo "Fetching pinned REXL3 PR #$REXL3_PR_NUMBER ($REXL3_BRANCH @ $REXL3_COMMIT_SHORT) ..."
  if ! git -C "$REXL3_SRC_DIR" fetch --depth 1 origin "$REXL3_COMMIT" 2>/dev/null; then
    git -C "$REXL3_SRC_DIR" fetch --depth 1 origin "refs/pull/$REXL3_PR_NUMBER/head" \
      || die "failed to fetch PR #$REXL3_PR_NUMBER ($REXL3_COMMIT) from $REXL3_REPO_URL"
  fi
  got_commit=$(git -C "$REXL3_SRC_DIR" rev-parse FETCH_HEAD)
  [[ "$got_commit" == "$REXL3_COMMIT" ]] || die "fetched commit $got_commit does not match pinned REXL3_COMMIT=$REXL3_COMMIT"
  git -C "$REXL3_SRC_DIR" checkout -q --detach "$REXL3_COMMIT"
fi

echo "Building rexl3-serve (PR #$REXL3_PR_NUMBER @ $REXL3_COMMIT_SHORT) for REXL3_CUDA_ARCH=$REXL3_CUDA_ARCH ..."
(
  cd "$REXL3_SRC_DIR"
  env -u REXL3_NO_CUDA -u GB_NO_CUDA -u GB_CUDA_ARCH \
    RUSTUP_TOOLCHAIN="$RUST_TOOLCHAIN" \
    RUSTC="$RUSTC_BIN" \
    REXL3_CUDA_ARCH="$REXL3_CUDA_ARCH" \
    REXL3_COMMIT="$REXL3_COMMIT" \
    "$CARGO_BIN" build --release --locked -p gb-server --bin rexl3-serve
) || die "cargo build --release --locked -p gb-server --bin rexl3-serve failed"

cp -f "$REXL3_SRC_DIR/target/release/rexl3-serve" "$REXL3_BIN"
chmod +x "$REXL3_BIN"
if [[ "$CLEAN_BUILD_TARGET" == 1 ]]; then
  rm -rf "$REXL3_SRC_DIR/target"
fi

verify_runtime
echo "$REXL3_COMMIT" > "$RECIPE_HOME/.rexl3_commit"
echo "SETUP DONE (PR #$REXL3_PR_NUMBER @ $REXL3_COMMIT_SHORT). Next: bash scripts/download_and_verify.sh"
