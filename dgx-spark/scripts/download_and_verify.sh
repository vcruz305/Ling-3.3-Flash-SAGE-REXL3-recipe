#!/usr/bin/env bash
# Download the pinned Ling-3.3-Flash 1.60 bpw pack from Hugging Face into $MODELS_DIR,
# then verify all 45 payload files (trunk, vision, and the bundled dspark/ draft) against SHA256SUMS.1.60bpw.
#   bash scripts/download_and_verify.sh              download (if needed) and verify
#   DRY_RUN=1 bash scripts/download_and_verify.sh    print the file plan; no network, no writes
# The pack is gated on Hugging Face: request access on the model page, then `hf auth login` or export HF_TOKEN.
# Pins are immutable, so there is no fallback to main: a revision that does not resolve stops the run.
# README.md and .gitattributes are excluded so model-card updates never break verification.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"

die() { echo "DOWNLOAD FAIL: $*" >&2; exit 1; }

MODE="${1:-}"
case "$MODE" in
  "") ;;
  *) die "unknown argument: $MODE (this recipe has one pack; no arguments are taken)" ;;
esac

if [[ "${DRY_RUN:-0}" != 1 ]]; then
  if ! command -v hf >/dev/null 2>&1; then
    python3 -c 'import huggingface_hub' 2>/dev/null || die "need the hf CLI or python3 huggingface_hub (pip install 'huggingface_hub[hf_xet]')"
  fi
fi

auth_hint() {
  echo >&2
  echo "AUTH HINT: $PACK_REPO is gated on Hugging Face. Open" >&2
  echo "  https://huggingface.co/$PACK_REPO" >&2
  echo "request access, then run 'hf auth login' (or export HF_TOKEN=...) and re-run this script." >&2
  echo >&2
}

plan_files() {
  awk -v pre="$2/" '
    { p = substr($0, index($0, "  ") + 2) }
    index(p, "/.cache/") > 0 { next }
    index(p, pre) != 1 { next }
    { print substr(p, length(pre) + 1) }' "$1"
}

verify_files() {
  local sums=$1 prefix=$2 filt n
  filt=$(mktemp "${TMPDIR:-/tmp}/verify.XXXXXX")
  awk -v pre="$prefix/" '
    { p = substr($0, index($0, "  ") + 2) }
    index(p, "/.cache/") > 0 { next }
    index(p, pre) != 1 { next }
    { print }' "$sums" > "$filt"
  n=$(wc -l < "$filt" | tr -d ' ')
  if (( n == 0 )); then rm -f "$filt"; die "no payload lines for $prefix in $(basename "$sums")"; fi
  if ( cd "$MODELS_DIR" && sha256sum -c --quiet "$filt" ); then
    echo "VERIFY PASS: $n files match $(basename "$sums") ($prefix)"
    rm -f "$filt"
  else
    rm -f "$filt"
    die "files under $MODELS_DIR differ from $(basename "$sums") ($prefix)"
  fi
}

# Download every missing payload file with the hf CLI (or huggingface_hub when hf is absent),
# turning a 401/403/gated failure into a clear access hint.
download_files() {
  local repo=$1 rev=$2 local_dir=$3 listing=$4
  local log rc=0
  log=$(mktemp "${TMPDIR:-/tmp}/hf.XXXXXX")
  mkdir -p "$local_dir"
  if command -v hf >/dev/null 2>&1; then
    local args=(download "$repo" --revision "$rev" --local-dir "$local_dir" --include)
    local f
    while IFS= read -r f; do
      if [[ -n "$f" ]]; then args+=("$f"); fi
    done < "$listing"
    HF_XET_HIGH_PERFORMANCE=1 hf "${args[@]}" >"$log" 2>&1 || rc=$?
  else
    HF_XET_HIGH_PERFORMANCE=1 HF_HUB_ENABLE_HF_TRANSFER=0 python3 - "$repo" "$rev" "$local_dir" "$listing" >"$log" 2>&1 <<'PY' || rc=$?
import sys
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import RevisionNotFoundError

repo, rev, local_dir, listing = sys.argv[1:5]
patterns = [line.strip() for line in open(listing) if line.strip()]
try:
    HfApi().model_info(repo, revision=rev)
except RevisionNotFoundError:
    sys.exit(f"pinned revision {rev} of {repo} does not resolve; refusing to fall back to another revision")
snapshot_download(repo_id=repo, revision=rev, local_dir=local_dir, max_workers=8, allow_patterns=patterns)
print(f"downloaded {len(patterns)} files of {repo} @ {rev[:12]} to {local_dir}")
PY
  fi
  cat "$log"
  if (( rc != 0 )); then
    if grep -Eqi '401|403|gated|GatedRepo|authentication|unauthorized|forbidden|token' "$log"; then
      auth_hint
    fi
    rm -f "$log"
    die "download of $repo @ ${rev:0:12} failed (exit $rc)"
  fi
  rm -f "$log"
}

check_disk() {
  mkdir -p "$MODELS_DIR"
  local free_gib
  free_gib=$(df -Pk "$MODELS_DIR" | awk 'NR==2 {print int($4 / 1048576)}')
  (( free_gib >= $1 )) || die "need $1 GiB free under $MODELS_DIR, have $free_gib GiB"
}

SUMS="$RECIPE_ROOT/$SUMS_PACK"
[[ -f "$SUMS" ]] || die "missing checksum file $SUMS"

LIST=$(mktemp "${TMPDIR:-/tmp}/list.XXXXXX")
plan_files "$SUMS" "$PACK_NAME" > "$LIST"
N=$(wc -l < "$LIST" | tr -d ' ')
(( N > 0 )) || { rm -f "$LIST"; die "no payload files for $PACK_NAME in $SUMS_PACK"; }
LOCAL_DIR="$MODELS_DIR/$PACK_NAME"
echo "plan: $PACK_REPO @ ${PACK_REV:0:12}: $N payload files -> $LOCAL_DIR"

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  sed 's/^/  /' "$LIST"
  echo "DRY_RUN: $N files planned, nothing downloaded or verified"
  rm -f "$LIST"
  exit 0
fi

MISSING=$(mktemp "${TMPDIR:-/tmp}/missing.XXXXXX")
while IFS= read -r f; do
  [[ -n "$f" && ! -f "$LOCAL_DIR/$f" ]] && echo "$f"
done < "$LIST" > "$MISSING"
N_MISS=$(wc -l < "$MISSING" | tr -d ' ')

if (( N_MISS > 0 )); then
  if [[ -f "$LOCAL_DIR/model-00001.safetensors" ]]; then
    check_disk 10
  elif [[ -f "$LOCAL_DIR/dspark/model-dspark-00001.safetensors" ]]; then
    check_disk 115
  else
    check_disk 125
  fi
  echo "$N_MISS of $N files missing under $LOCAL_DIR; downloading ..."
  download_files "$PACK_REPO" "$PACK_REV" "$LOCAL_DIR" "$MISSING"
else
  echo "all $N files already present under $LOCAL_DIR; running SHA-256 verification"
fi
rm -f "$LIST" "$MISSING"

verify_files "$SUMS" "$PACK_NAME"
echo "DOWNLOAD AND VERIFY DONE"
