#!/usr/bin/env bash
# Fetch the pinned assets with the downloader this org already runs.
#
# The machinery lives in scripts/lib/hf_gguf.sh, vendored verbatim from
# ai/llm-server: plan before transfer, refuse when free space is under 1.2x the
# need, one downloader per repository, and a `[hb] done/target GiB (%) at MB/s,
# ETA` beat with stalls named. This file adds only what is specific to this
# repository: reading the pins out of assets.lock.json, the approval gate for
# large transfers, and the sha256 check against the lock - the hub verifies its
# own chunks, the lock is the contract published with this code.
#
# Usage:
#   scripts/fetch_assets.sh                      # every asset
#   scripts/fetch_assets.sh --asset tokenizer_files
#   scripts/fetch_assets.sh --asset base_model_bnb4bit --plan
#   scripts/fetch_assets.sh --verify             # re-hash what is cached
#   scripts/fetch_assets.sh --list               # what the lock pins
#
# Environment:
#   ASSET_CACHE       cache root (default: ${GPU_CACHE_DIR:-$HOME/.cache/llm-adapter}/assets)
#   DOWNLOAD_IMAGE    image whose venv carries huggingface_hub
#   HF_TOKEN          bearer token for gated repos
#   MAX_AUTO_FETCH_GIB / FETCH_CONFIRM
#                     transfers above MAX_AUTO_FETCH_GIB need FETCH_CONFIRM
#   ASSET_LOCK        alternative lock file, for tests
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
. "$REPO_ROOT/scripts/lib/hf_gguf.sh"

LOCK="${ASSET_LOCK:-$REPO_ROOT/assets.lock.json}"
CACHE="${ASSET_CACHE:-${GPU_CACHE_DIR:-$HOME/.cache/llm-adapter}/assets}"
DOWNLOAD_IMAGE="${DOWNLOAD_IMAGE:-docker.io/unsloth/unsloth:core-nightly-2026.11.08}"
MAX_AUTO_FETCH_GIB="${MAX_AUTO_FETCH_GIB:-1}"
CONFIRM_PHRASE="${CONFIRM_PHRASE:-DOWNLOAD-42GB}"
ONLY=""
MODE=fetch

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
die() { printf 'fetch_assets: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --asset) ONLY="${2:-}"; shift 2 ;;
    --plan) MODE=plan; shift ;;
    --verify) MODE=verify; shift ;;
    --list) MODE=list; shift ;;
    --cache) CACHE="${2:-}"; shift 2 ;;
    -h | --help) sed -n '2,26p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

[ -f "$LOCK" ] || die "missing lock file: $LOCK"
jq -e '.assets | type == "array" and length > 0' "$LOCK" >/dev/null || die "lock has no assets"
if [ "$MODE" = list ]; then
  jq -r '.assets[] | "\(.id)\t\(.repo)\t\(.revision)\t\(.files | length) files\t\([.files[].bytes] | add) bytes"' "$LOCK"
  exit 0
fi

# Per-asset work: verify is offline, plan resolves sizes from the lock alone, and
# only a transfer needs podman plus the download image.
for idx in $(jq -r '.assets | to_entries[] | select(.value.id == "'"${ONLY:-__all__}"'" or "'"${ONLY:-__all__}"'" == "__all__") | .key' "$LOCK"); do
  id=$(jq -r ".assets[$idx].id" "$LOCK")
  repo=$(jq -r ".assets[$idx].repo" "$LOCK")
  rev=$(jq -r ".assets[$idx].revision" "$LOCK")
  dest="$CACHE/$repo/$rev"
  hub_cache="$CACHE/_hub"
  mkdir -p "$dest" "$hub_cache"

  # Presence is size against the pin, which is what the vendored downloader does
  # too; correctness is decided by the hash pass below, never by a marker file.
  present=0 need=0 count=0 missing=0
  while IFS=$'\t' read -r path bytes; do
    count=$((count + 1))
    case "$path" in /* | *..*) die "unsafe path in lock: $path" ;; esac
    if [ -f "$dest/$path" ] && [ "$(stat -c %s "$dest/$path")" = "$bytes" ]; then
      present=$((present + bytes))
    else
      need=$((need + bytes)); missing=$((missing + 1))
    fi
  done < <(jq -r ".assets[$idx].files[] | [.path, .bytes] | @tsv" "$LOCK")

  hum() { awk -v b="$1" 'BEGIN { if (b >= 1073741824) printf "%.2f GiB", b / 1073741824;
                                 else printf "%.1f MiB", b / 1048576 }'; }
  log "asset=$id repo=$repo revision=${rev:0:12} pinned=$count files"
  log "on disk by size: $(hum "$present") in $((count - missing)) file(s); missing $(hum "$need") in $missing file(s)"

  if [ "$MODE" = plan ]; then
    continue
  fi

  if [ "$MODE" = verify ]; then
    [ "$missing" = 0 ] || die "$id is not complete in $dest: $missing file(s) absent"
  else
    if [ "$need" -gt $((MAX_AUTO_FETCH_GIB * 1073741824)) ] &&
      [ "${FETCH_CONFIRM:-}" != "$CONFIRM_PHRASE" ]; then
      die "$(hum "$need") exceeds MAX_AUTO_FETCH_GIB=$MAX_AUTO_FETCH_GIB; authorise it with FETCH_CONFIRM=$CONFIRM_PHRASE"
    fi
    if [ "$need" = 0 ]; then
      log "nothing to transfer"
    else
      command -v podman >/dev/null 2>&1 || die "podman is required to transfer $(hum "$need")"
      podman image exists "$DOWNLOAD_IMAGE" 2>/dev/null || die "image missing: $DOWNLOAD_IMAGE"
      patterns=$(jq -r ".assets[$idx].files | map(.path) | join(\",\")" "$LOCK")
      export GGUF_HB_INTERVAL="${HB_INTERVAL:-30}"
      GGUF_LOG_PREFIX="[hf]" hf_gguf_download "$DOWNLOAD_IMAGE" "$dest" "$hub_cache" \
        "$repo" "$rev" "$patterns" "${HF_TOKEN:-}"
    fi
  fi

  # The acceptance test. The hub checked its chunks; this checks the pin.
  ok=0 bad=0
  while IFS=$'\t' read -r path bytes sha; do
    target="$dest/$path"
    if [ ! -f "$target" ] || [ "$(stat -c %s "$target")" != "$bytes" ]; then
      log "missing or wrong size: $path"; bad=$((bad + 1)); continue
    fi
    got=$(sha256sum "$target" | cut -d' ' -f1)
    if [ "$got" != "$sha" ]; then
      log "sha256 mismatch $path: want $sha got $got"; bad=$((bad + 1)); continue
    fi
    ok=$((ok + 1))
  done < <(jq -r ".assets[$idx].files[] | [.path, .bytes, .sha256] | @tsv" "$LOCK")
  log "asset=$id verified=$ok of $count failed=$bad"
  [ "$bad" = 0 ] || die "$bad file(s) failed verification for $id"

  jq -Sn --arg id "$id" --arg repo "$repo" --arg rev "$rev" --argjson files "$count" \
    '{id: $id, repo: $repo, revision: $rev, files: $files, verified_by: "assets.lock.json"}' \
    >"$dest/.asset-applied.$id.json"
  log "marker written: $dest/.asset-applied.$id.json"
done
log "done mode=$MODE cache=$CACHE"
