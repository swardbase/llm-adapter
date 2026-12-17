#!/usr/bin/env bash
# Download pinned external assets from assets.lock.json, verify every file
# against its sha256, and cache the result so the 45 GB base model is fetched
# once and reused by the probe, training and evaluation runs.
#
# Design rules:
#   * nothing is downloaded that is not pinned in assets.lock.json;
#   * a file is only accepted after its sha256 matches the lock;
#   * downloads go to a .part file first, so an interrupted run never leaves a
#     half-written model that a later run would trust;
#   * a cached file with a matching marker and size is skipped without reading
#     it; --verify forces a full re-hash.
#
# Usage:
#   scripts/fetch_assets.sh [--asset ID] [--verify] [--list] [--cache DIR]
#
# Environment:
#   ASSET_CACHE / GPU_CACHE_DIR  cache root (default: ${GPU_CACHE_DIR:-$HOME/.cache/llm-adapter}/assets)
#   HF_TOKEN                     optional bearer token for gated repos
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LOCK="$REPO_ROOT/assets.lock.json"
CACHE="${ASSET_CACHE:-${GPU_CACHE_DIR:-$HOME/.cache/llm-adapter}/assets}"
ONLY=""
VERIFY=0
LIST=0

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
die() {
  printf 'fetch_assets: %s\n' "$*" >&2
  exit 1
}

while [ $# -gt 0 ]; do
  case "$1" in
    --asset) ONLY="${2:-}"; shift 2 ;;
    --verify) VERIFY=1; shift ;;
    --list) LIST=1; shift ;;
    --cache) CACHE="${2:-}"; shift 2 ;;
    -h | --help) sed -n '2,26p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

command -v curl >/dev/null || die "curl is required"
command -v jq >/dev/null || die "jq is required"
command -v sha256sum >/dev/null || die "sha256sum is required"
[ -f "$LOCK" ] || die "missing lock file: $LOCK"
jq -e '.assets | type == "array" and length > 0' "$LOCK" >/dev/null || die "lock has no assets"

if [ "$LIST" = 1 ]; then
  jq -r '.assets[] | "\(.id)\t\(.repo)\t\(.revision)\t\(.files | length) files\t\(.files_total_bytes) bytes"' "$LOCK"
  exit 0
fi

mkdir -p "$CACHE"
CACHE=$(cd "$CACHE" && pwd)
log "cache=$CACHE"

sha_of() { sha256sum "$1" | cut -d' ' -f1; }

total_assets=0
pinned_repos=$(jq -r '.assets[].repo' "$LOCK" | sort -u)

for idx in $(jq -r '.assets | to_entries[] | .key' "$LOCK"); do
  id=$(jq -r ".assets[$idx].id" "$LOCK")
  repo=$(jq -r ".assets[$idx].repo" "$LOCK")
  rev=$(jq -r ".assets[$idx].revision" "$LOCK")

  # Defense in depth: the lock is the allowlist, and a repo id that is not in it
  # is never contacted, even if someone edits a single entry's file list.
  if ! printf '%s\n' "$pinned_repos" | grep -qx "$repo"; then
    die "asset $id references unpinned repo $repo"
  fi
  if [ -n "$ONLY" ] && [ "$ONLY" != "$id" ]; then
    continue
  fi
  if [ -z "$rev" ] || [ "$rev" = "null" ]; then
    die "asset $id has no pinned revision"
  fi

  dest="$CACHE/$repo/$rev"
  mkdir -p "$dest"
  total_assets=$((total_assets + 1))
  n_total=$(jq -r ".assets[$idx].files | length" "$LOCK")
  log "asset=$id repo=$repo revision=${rev:0:12} -> ${dest#"$CACHE"/}"

  n_ok=0
  n_get=0
  n_bytes=0
  while IFS=$'\t' read -r path bytes want; do
    [ -n "$path" ] || continue
    case "$path" in
      /* | *..*) die "unsafe path in lock: $path" ;;
    esac
    target="$dest/$path"
    mkdir -p "$(dirname "$target")"

    if [ -f "$target" ] && [ -f "$target.sha256ok" ] &&
      [ "$(stat -c %s "$target")" = "$bytes" ] && [ "$VERIFY" = 0 ]; then
      n_ok=$((n_ok + 1))
      continue
    fi

    got=$(sha_of "$target" 2>/dev/null || echo "")
    if [ -f "$target" ] && [ "$got" = "$want" ]; then
      : >"$target.sha256ok"
      n_ok=$((n_ok + 1))
      continue
    fi

    url="https://huggingface.co/$repo/resolve/$rev/$path"
    log "get $path ($bytes bytes)"
    auth=()
    [ -n "${HF_TOKEN:-}" ] && auth=(-H "Authorization: Bearer $HF_TOKEN")
    part="$target.part"
    trap 'rm -f "$part" 2>/dev/null || true' EXIT
    curl -fL --retry 3 --retry-delay 5 --connect-timeout 20 \
      "${auth[@]}" -o "$part" "$url" || die "download failed: $url"
    trap - EXIT

    actual=$(sha_of "$part")
    [ "$actual" = "$want" ] || die "sha256 mismatch for $path: want $want got $actual"
    actual_bytes=$(stat -c %s "$part")
    [ "$actual_bytes" = "$bytes" ] ||
      die "size mismatch for $path: want $bytes got $actual_bytes"
    mv "$part" "$target"
    : >"$target.sha256ok"
    n_get=$((n_get + 1))
    n_bytes=$((n_bytes + bytes))
  done < <(jq -r ".assets[$idx].files[] | [.path, .bytes, .sha256] | @tsv" "$LOCK")

  n_have=$(find "$dest" -name '*.sha256ok' 2>/dev/null | wc -l)
  [ "$n_have" -ge "$n_total" ] ||
    die "asset $id incomplete: $n_have of $n_total files verified"
  # Per-asset marker: callers that only need one asset (the CPU encoding gate
  # needs 5 MB, not 45 GB) must be able to tell that apart from a full cache.
  jq -Sn --arg id "$id" --arg repo "$repo" --arg rev "$rev" --argjson files "$n_total" \
    '{id: $id, repo: $repo, revision: $rev, files: $files}' \
    >"$dest/.asset-applied.$id.json"
  log "asset=$id verified=$n_ok fetched=$n_get fetched_bytes=$n_bytes"
done

# The whole-lock marker is only written when every asset in the lock is present,
# so a partial fetch can never be mistaken for a complete base-model cache.
complete=1
while IFS=$'\t' read -r id repo rev; do
  [ -f "$CACHE/$repo/$rev/.asset-applied.$id.json" ] || complete=0
done < <(jq -r '.assets[] | [.id, .repo, .revision] | @tsv' "$LOCK")
if [ "$complete" = 1 ]; then
  jq -S '.assets | map({id, repo, revision})' "$LOCK" >"$CACHE/lock.applied.json"
  log "lock complete"
else
  log "lock incomplete: some assets were not fetched (per-asset markers only)"
fi
log "done assets=$total_assets cache=$CACHE"
