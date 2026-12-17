#!/usr/bin/env bash
# Fetch one pinned asset with the Hugging Face client, then verify every file
# against assets.lock.json.
#
# Why this exists next to fetch_assets.sh: that script moves bytes with curl,
# which is what a bare CI runner can do, but it can never speak the Xet protocol
# the hub actually serves these weights over. This script runs the hub client
# inside an image that is already on the GPU host (its venv carries
# huggingface_hub), so the transfer gets chunked downloads and .incomplete
# resume, and nothing is installed on the host.
#
# Verification stays ours. The hub checks chunks; assets.lock.json is the
# contract that ships with this repository, so every pinned file is hashed here
# before the asset is called complete.
#
# Usage:
#   scripts/fetch_hub.sh --asset ID [--image REF] [--cache DIR] [--verify]
#
# Environment:
#   ASSET_CACHE / GPU_CACHE_DIR  cache root (default: ${GPU_CACHE_DIR:-$HOME/.cache/llm-adapter}/assets)
#   DOWNLOAD_IMAGE               image whose venv carries huggingface_hub
#   HF_TOKEN                     bearer token, passed through when set
#   HF_HOME_HOST                 shared hub cache on the host (default: <cache>/_hub)
#   HB_INTERVAL                  heartbeat period in seconds (default 30)
#   ASSET_LOCK                   alternative lock file, for tests
#
# Log conventions follow ai/llm-server scripts/lib/hf_gguf.sh, so one format is
# read across repositories: a plan line before any transfer, then
# `[hb] done/target GiB (%) at MB/s, ETA` with a stalled window named as such.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LOCK="${ASSET_LOCK:-$REPO_ROOT/assets.lock.json}"
CACHE="${ASSET_CACHE:-${GPU_CACHE_DIR:-$HOME/.cache/llm-adapter}/assets}"
IMAGE="${DOWNLOAD_IMAGE:-docker.io/unsloth/unsloth:core-nightly-2026.11.08}"
HB="${HB_INTERVAL:-30}"
ONLY=""
VERIFY=0
PLAN=0

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
die() { printf 'fetch_hub: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --asset) ONLY="${2:-}"; shift 2 ;;
    --image) IMAGE="${2:-}"; shift 2 ;;
    --cache) CACHE="${2:-}"; shift 2 ;;
    --verify) VERIFY=1; shift ;;
    --plan) PLAN=1; shift ;;
    *) die "unknown argument: $1" ;;
  esac
done

[ -n "$ONLY" ] || die "--asset ID is required (this script is per-asset on purpose)"
[ -f "$LOCK" ] || die "lock not found: $LOCK"
# Checked only when bytes must move: --verify of a complete cache has to work on a
# machine with no container runtime, which is also how the check is tested here.
if ! command -v podman >/dev/null 2>&1; then
  log "podman is absent: only an already complete cache can be verified here"
fi

asset_idx=$(jq -r --arg id "$ONLY" '.assets | to_entries[] | select(.value.id==$id) | .key' "$LOCK")
[ -n "$asset_idx" ] || die "$ONLY is not pinned in $LOCK"
repo=$(jq -r ".assets[$asset_idx].repo" "$LOCK")
rev=$(jq -r ".assets[$asset_idx].revision" "$LOCK")
[ "$rev" != "null" ] || die "asset $ONLY has no pinned revision"

dest="$CACHE/$repo/$rev"
hub_cache="${HF_HOME_HOST:-$CACHE/_hub}"
mkdir -p "$dest" "$hub_cache"

# One fetcher per repository. Two writers of .incomplete corrupt each other, and
# the parallel file loop in fetch_assets.sh would widen the same hole.
safe=$(printf '%s' "$repo" | tr -c 'A-Za-z0-9._-' '-')
lockfile="$CACHE/.fetch.lock.$safe"
exec 8>>"$lockfile"
flock -n 8 || die "a fetch for $repo is already running ($lockfile is held)"

# --- plan, printed before anything is transferred -------------------------
# Sizes come from the lock, presence from the cache, so the line is honest even
# when nothing has been fetched yet.
mapfile -t want < <(jq -r ".assets[$asset_idx].files[] | [.path, .bytes, .sha256] | @tsv" "$LOCK")
need=0
present=0
n_present=0
n_need=0
shadowing=0
shadow_bytes=0
declare -A missing_paths=()
for line in "${want[@]}"; do
  IFS=$'\t' read -r path bytes _ <<<"$line"
  case "$path" in
    /* | *..*) die "unsafe path in lock: $path" ;;
  esac
  # A file counts as present only when this repository has hashed it: that is what
  # .sha256ok means. Size alone does not, and treating it as proof is how a corrupt
  # file of the right length would be skipped forever - the plan would report
  # "nothing to do" while the final verification failed on every run.
  if [ -f "$dest/$path" ] && [ -f "$dest/$path.sha256ok" ] &&
    [ "$(stat -c %s "$dest/$path")" = "$bytes" ]; then
    present=$((present + bytes))
    n_present=$((n_present + 1))
  else
    # An unverified file of the right size is still handed to the hub client: it
    # re-checks content through Xet, so an unhashed copy is repaired, not trusted.
    need=$((need + bytes))
    n_need=$((n_need + 1))
    missing_paths["$path"]=1
    if [ -f "$dest/$path" ]; then
      shadowing=$((shadowing + 1))
      shadow_bytes=$((shadow_bytes + bytes))
    fi
  fi
done
free=$(df -B1 --output=avail "$CACHE" | tail -1 | tr -d ' ')
gib() { awk -v b="$1" 'BEGIN {printf "%.1f", b / 1073741824}'; }
hum() { awk -v b="$1" 'BEGIN { if (b >= 1073741824) printf "%.2f GiB", b / 1073741824;
                                  else printf "%.1f MiB", b / 1048576 }'; }

# One awk for the whole beat line, in the shape ai/llm-server uses. Keeping the
# arithmetic in a single program rather than in nested shell substitutions is what
# makes the line readable enough to trust - and a beat nobody can read is not a
# beat.
beat() { # $1 now-bytes, $2 prev-bytes, $3 waited, $4 stall
  awk -v now="$1" -v base="$baseline" -v need="$need" -v prev="$2" -v hb="$HB" \
    -v t="$3" -v stall="$4" '
    function gibf(b) { return sprintf("%.1f", b / 1073741824) }
    function hms(s) {
      if (s >= 3600) return sprintf("%dh%02dm", int(s / 3600), int(s / 60) % 60)
      if (s >= 60) return sprintf("%dm%02ds", int(s / 60), int(s) % 60)
      return sprintf("%ds", int(s))
    }
    BEGIN {
      if (need <= 0) { print "nothing to transfer"; exit }
      done = now - base; if (done < 0) done = 0
      shown = done; if (shown > need) shown = need
      win = (now - prev) / hb
      avg = (t > 0) ? done / t : 0
      rate = (win > 0) ? win : avg
      # A window can be negative when the client moves a finished file out of its
      # cache: bytes did not flow backwards, they changed category. Report it as no
      # movement (the stall flag already carries it) rather than as a negative rate.
      if (win < 0) win = 0
      s = gibf(shown) "/" gibf(need) " GiB (" sprintf("%.1f", shown * 100 / need) "%)"
      if (stall > 0) s = s ", stalled " stall "s"
      s = s sprintf(" at %.1f MB/s", win / 1048576)
      if (shown < need) {
        if (rate > 0) s = s ", ETA " hms((need - shown) / rate)
        else s = s ", ETA unknown"
      }
      print s
    }'
}
log "asset=$ONLY repo=$repo revision=${rev:0:12}"
log "plan: ${#want[@]} files, $(hum "$need") to download, $(hum "$present") present, $(hum "$free") free"
if [ "$need" -gt 0 ] && [ "$free" -lt $((need * 6 / 5)) ]; then
  die "not enough free space: need $(hum "$need"), free $(hum "$free") (want 1.2x headroom)"
fi
if [ "$need" -eq 0 ]; then
  log "nothing to transfer; verifying in place"
fi

# Budget. The numbers here are the ones a fetch is approved on, so they are stated
# as a promise about bytes that will NOT move: verified files are not re-read, not
# re-hashed and not re-transferred, because they never enter allow_patterns. The
# rate is the single-stream figure measured from this host (one accepted 1.798 GiB
# shard against the job window that produced it); the hub client pulls chunks in
# parallel, so it is an upper bound on the time, not a forecast.
inflight=$(find "$dest" \( -name '*.incomplete' -o -name '*.part' \) -print0 2>/dev/null |
  xargs -0 -r stat -c %s 2>/dev/null | awk '{t+=$1} END {print t+0}')
log "budget: transfer=$(hum "$need") in $n_need file(s), already verified=$(hum "$present") in $n_present file(s) (will not be re-downloaded)"
if [ "$shadowing" -gt 0 ]; then
  log "budget: $shadowing file(s) of $(hum "$shadow_bytes") on disk without a hash marker - re-verified by the hub, not assumed good"
fi
if [ "$inflight" -gt 0 ]; then
  log "budget: $(hum "$inflight") already in flight (partial files) - resumed, not restarted"
fi
if [ "$need" -gt 0 ]; then
  # Computed outside the log line: awk's parentheses close a command substitution
  # early, which is a syntax error that only appears when the line is parsed.
  rate=${BUDGET_RATE_MB:-11}
  eta=$(awk -v n="$need" -v r="$rate" 'BEGIN { s = n / (r * 1048576); printf "%dh%02dm", int(s / 3600), int(s / 60) % 60 }')
  log "budget: estimate at ${rate} MB/s is $eta (single-stream bound; the hub client pulls chunks in parallel and is usually faster)"
fi
if [ "$PLAN" = 1 ]; then
  log "plan only: no transfer performed"
  exit 0
fi

# --- the download --------------------------------------------------------
# allow_patterns is built from the exact pinned paths, so the client cannot pull
# a file the lock does not pin.
container=""
if [ "$need" -gt 0 ]; then
  patterns_json=$(printf '%s\n' "${!missing_paths[@]}" | jq -Rn '[inputs] | map(select(length > 0))')
  dl_name="hub-dl-$(printf '%s' "$safe" | tr -c 'A-Za-z0-9._-' '-')"
py='
import json, os, sys
from huggingface_hub import snapshot_download

repo = os.environ["HF_REPO"]
rev = os.environ["HF_REVISION"]
dest = os.environ["HF_DEST"]
patterns = json.loads(os.environ["HF_PATTERNS"])
token = os.environ.get("HF_TOKEN") or None
if not patterns:
    print("[hf] nothing to fetch", flush=True)
    sys.exit(0)
print("[hf] fetching %d pinned paths from %s@%s" % (len(patterns), repo, rev[:12]), flush=True)
snapshot_download(repo, revision=rev, local_dir=dest, allow_patterns=patterns, token=token,
                  max_workers=int(os.environ.get("HF_MAX_WORKERS", "8")))
print("[hf] snapshot_download returned", flush=True)
'

auth=()
[ -n "${HF_TOKEN:-}" ] && auth=(-e "HF_TOKEN=${HF_TOKEN}" -e "HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}")

  command -v podman >/dev/null 2>&1 || die "podman is required to transfer $(gib "$need") GiB; use fetch_assets.sh (curl) where it is absent"
  # -d, not foreground: the loop below has to keep the log moving while the hub
  # client is quiet between chunk updates, which is how a 42 GiB fetch reads as
  # progress instead of a hang.
  # No --rm: it deletes the container on exit, so `podman wait` has no container
  # to read an exit code from, which would fail a fetch that actually worked.
  container=$(podman run -d --name "$dl_name" \
    -v "$dest:/workspace/dest:rw" \
    -v "$hub_cache:/workspace/.cache/huggingface:rw" \
    -e HF_HOME=/workspace/.cache/huggingface \
    -e "HF_REPO=$repo" -e "HF_REVISION=$rev" \
    -e "HF_DEST=/workspace/dest" -e "HF_PATTERNS=$patterns_json" \
    "${auth[@]}" \
      --entrypoint /bin/sh "$IMAGE" -c \
      'if [ -x /opt/unsloth-venv/bin/python3 ]; then PY=/opt/unsloth-venv/bin/python3; else PY=python3; fi; exec "$PY" -c "$1"' sh "$py")
fi

# --- heartbeat -----------------------------------------------------------
# Sum the landed files and the in-flight ones: the hub moves a finished file out
# of .cache, so watching either side alone is not monotonic and a beat based on
# it reports a stall that is not happening.
baseline=$(du -sb "$dest" 2>/dev/null | cut -f1 || echo 0)
: "${baseline:=0}"
if [ -n "$container" ]; then
  waited=0
  prev="$baseline"
  stall=0
  while podman ps -q --filter "id=$container" | grep -q .; do
    sleep "$HB"
    podman ps -q --filter "id=$container" | grep -q . || break
    waited=$((waited + HB))
    now=$(du -sb "$dest" 2>/dev/null | cut -f1 || echo "$prev")
    [ -n "$now" ] || now="$prev"
    if [ "$now" -gt "$prev" ]; then stall=0; else stall=$((stall + HB)); fi
    log "[hb] $(beat "$now" "$prev" "$waited" "$stall")"
    prev="$now"
  done
  podman logs "$container" 2>&1 | tail -20 | sed 's/^/  /' || true
  rc=0
  podman wait "$container" >/dev/null 2>&1 || rc=$?
  # Partial files stay where the client left them: .incomplete is what makes a
  # resume possible, so an interruption must not turn into a restart.
  podman rm -f "$container" >/dev/null 2>&1 || true
  [ "$rc" = 0 ] || die "hub download failed (exit $rc); partial files are kept for a resume"
fi

# --- verification, ours --------------------------------------------------
n_ok=0
n_bad=0
for line in "${want[@]}"; do
  IFS=$'\t' read -r path bytes sha <<<"$line"
  target="$dest/$path"
  if [ ! -f "$target" ]; then
    log "missing $path"
    n_bad=$((n_bad + 1))
    continue
  fi
  if [ "$(stat -c %s "$target")" != "$bytes" ]; then
    log "size mismatch $path: want $bytes got $(stat -c %s "$target")"
    n_bad=$((n_bad + 1))
    continue
  fi
  if [ ! -f "$target.sha256ok" ] || [ "$VERIFY" = 1 ]; then
    got=$(sha256sum "$target" | cut -d' ' -f1)
    if [ "$got" != "$sha" ]; then
      log "sha256 mismatch $path: want $sha got $got"
      n_bad=$((n_bad + 1))
      continue
    fi
    : >"$target.sha256ok"
  fi
  n_ok=$((n_ok + 1))
done

log "asset=$ONLY verified=$n_ok of ${#want[@]} failed=$n_bad"
if [ "$n_bad" = 0 ]; then
  jq -Sn --arg id "$ONLY" --arg repo "$repo" --arg rev "$rev" --argjson files "${#want[@]}" \
    '{id: $id, repo: $repo, revision: $rev, files: $files, fetched_by: "fetch_hub.sh"}' \
    >"$dest/.asset-applied.$ONLY.json"
  log "asset marker written"
else
  die "$n_bad file(s) failed verification for $ONLY"
fi
log "done asset=$ONLY cache=$CACHE"
