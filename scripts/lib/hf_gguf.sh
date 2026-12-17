#!/usr/bin/env bash
# Vendored verbatim from ai/llm-server scripts/lib/hf_gguf.sh
# (commit eac5be1276d1c5c1f77616e079d80e25c7b5348a, copied 2026-12-17). Do not edit: divergence from the file
# that already moved 26.8 GiB shards on this host is the thing this avoids.
#
# Known limitation for this repository: the shard regex matches *-00001-of-00033
# .gguf, so the hardlink-reuse path is inert for model-0000X-of-00033.safetensors.
# Files are still fetched, planned and measured correctly; a byte-identical shard
# across revisions is simply downloaded again.
# Shared Hugging Face GGUF downloader, sourced by scripts/unsloth.sh and
# scripts/strata.sh. It runs in the Unsloth core image (its venv carries
# huggingface_hub) and does three things the plain hub client does not:
#   * prints a plan first (files, bytes to fetch, bytes present, free space);
#   * reuses a byte-identical shard (the 26.8 GiB engram table of the 4-shard
#     Qwen3.8-Flash-Next quants) from a quant already on disk by hardlinking
#     it instead of downloading it again;
#   * keeps CI logs alive: live hub output plus a [hb] heartbeat with the
#     bytes landed on disk about every 30 s.
#
# hf_gguf_download <image> <dest-dir> <hf-cache-dir> <repo> <revision> \
#                  <patterns-csv> [hf-token]
# GGUF_LOG_PREFIX optionally restyles the plan lines (default "[hf]").

hf_gguf_download() {
  local image="$1" dest="$2" cache="$3" repo="$4" revision="$5" patterns="$6" token="${7:-}"
  local pfx="${GGUF_LOG_PREFIX:-[hf]}"

  local -a args=(
    --rm
    -v "${dest%/*}:/workspace/models:rw"
    -v "${cache}:/workspace/.cache/huggingface:rw"
    -e HF_HOME=/workspace/.cache/huggingface
    -e "HF_REPO=${repo}"
    -e "HF_REVISION=${revision}"
    -e "HF_DEST=/workspace/models/$(basename "${dest}")"
    -e "HF_PATTERNS=${patterns}"
    -e "GGUF_PREFIX=${pfx}"
  )
  if [[ -n "${token}" ]]; then
    args+=(-e "HF_TOKEN=${token}" -e "HUGGING_FACE_HUB_TOKEN=${token}")
  fi

  # One downloader per repository: a second run would write the same
  # .incomplete files and corrupt both downloads, so refuse while one lives.
  local dl_name
  dl_name="hf-gguf-dl-$(basename "${repo}" | tr -c 'A-Za-z0-9._-' '-')"
  if [[ -n "$(podman ps -q --filter "name=^${dl_name}$")" ]]; then
    printf '%s a download for %s is already running: %s\n' \
      "${pfx}" "${repo}" "${dl_name}" >&2
    return 1
  fi
  args+=(--name "${dl_name}")

  # Say what is about to happen before the container starts, so a long run is
  # never a black box: the plan line below adds bytes and reuse decisions.
  printf '%s ensuring %s in %s\n' "${pfx}" "${repo}" "${dest}"
  printf '%s revision: %s\n' "${pfx}" "${revision}"
  printf '%s patterns: %s\n' "${pfx}" "${patterns}"

  local download_script
  read -r -d '' download_script <<'EOF' || true
set -eu
if [ -x /opt/unsloth-venv/bin/python3 ]; then
  PY=/opt/unsloth-venv/bin/python3
else
  PY=python3
fi
exec "$PY" -c 'import fnmatch, os, re, sys
from huggingface_hub import HfApi, snapshot_download

repo = os.environ["HF_REPO"]
dest = os.environ["HF_DEST"]
patterns = [p for p in os.environ["HF_PATTERNS"].split(",") if p]
token = os.environ.get("HF_TOKEN") or None
revision = os.environ.get("HF_REVISION") or None
PFX = os.environ.get("GGUF_PREFIX", "[hf]")

shard_re = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


def gib(n):
    return n / 1024 ** 3


api = HfApi(token=token)
info = api.repo_info(repo, files_metadata=True, revision=revision)
matched = [f for f in info.siblings if any(fnmatch.fnmatch(f.rfilename, p) for p in patterns)]
if not matched:
    sys.exit("no files match %s in %s at %s" % (patterns, repo, revision or "main"))
print(PFX + "resolved revision: %s" % info.sha, flush=True)

# A split quant stores its engram table in the last shard. That shard is
# byte-identical across the 4-shard quants of this repo, so it can be linked
# from a quant that is already on disk instead of downloaded again.
shards = {}
for f in matched:
    m = shard_re.match(os.path.basename(f.rfilename))
    if m:
        shards.setdefault(os.path.dirname(f.rfilename), []).append((int(m.group(2)), f))

reusable = {}
for d, entries in shards.items():
    idx, last = max(entries)
    if not last.lfs:
        continue
    for other in info.siblings:
        if other.rfilename == last.rfilename or not other.lfs:
            continue
        if other.lfs.sha256 != last.lfs.sha256:
            continue
        path = os.path.join(dest, other.rfilename)
        if os.path.isfile(path) and os.path.getsize(path) == (other.size or 0):
            reusable[last.rfilename] = path
            break

os.makedirs(dest, exist_ok=True)
present = need = 0
for f in matched:
    path = os.path.join(dest, f.rfilename)
    size = f.size or 0
    if os.path.isfile(path) and os.path.getsize(path) == size:
        present += size
    elif f.rfilename in reusable:
        present += size
    else:
        need += size

free = os.statvfs(dest).f_bavail * os.statvfs(dest).f_frsize
print(PFX + "plan: %d files, %.1f GiB to download, %.1f GiB already present, %.1f GiB free"
      % (len(matched), gib(need), gib(present), gib(free)), flush=True)
for name, path in reusable.items():
    print(PFX + "reusing %s for %s" % (path, name), flush=True)
if need and free < need * 1.2:
    sys.exit("not enough free space: need %.1f GiB, free %.1f GiB" % (gib(need), gib(free)))

# Hand the amount to fetch to the heartbeat: the destination may hold other
# quants as well, so the progress is measured as the growth of the directory
# over the baseline the caller recorded, and this file says what is left to go.
try:
    with open(os.path.join(dest, ".hf_gguf_plan"), "w") as plan:
        plan.write("%d %d %s\n" % (need, present, repo))
except OSError as e:
    print(PFX + "warning: cannot write the plan file: %s" % e, flush=True)

ignore = list(reusable)
if ignore:
    snapshot_download(repo, local_dir=dest, allow_patterns=patterns,
                      ignore_patterns=ignore, token=token, revision=revision)
else:
    snapshot_download(repo, local_dir=dest, allow_patterns=patterns,
                      token=token, revision=revision)

for name, path in reusable.items():
    target = os.path.join(dest, name)
    if os.path.isfile(target):
        continue
    os.makedirs(os.path.dirname(target), exist_ok=True)
    try:
        os.link(path, target)
        print(PFX + "hardlinked %s" % target, flush=True)
    except OSError:
        import shutil
        shutil.copyfile(path, target)
        print(PFX + "copied %s (hardlink failed)" % target, flush=True)
' 
EOF

  # The destination may hold other quants, so progress is the growth of the
  # directory over the baseline, and the amount to fetch comes from the plan
  # file the downloader writes into it once it has resolved the revision.
  # The destination may not exist yet (a first download of a new repo). Create
  # it so the heartbeat has something to measure, and keep a failing du
  # non-fatal: under `set -e` with pipefail the assignment would abort the
  # whole script, silently, because stderr is dropped here.
  mkdir -p "${dest}"
  local baseline
  baseline="$(du -sb "${dest}" 2>/dev/null | cut -f1 || true)"
  [[ -n "${baseline}" ]] || baseline=0
  # Shorten the beat when testing the shape of the line.
  local hb="${GGUF_HB_INTERVAL:-30}"

  # Run in background so the loop below can keep the log moving while the hub
  # client itself is quiet between progress updates.
  podman run "${args[@]}" --entrypoint /bin/sh "${image}" -c "${download_script}" &
  local pid=$! waited=0 prev="${baseline}"
  while kill -0 "$pid" 2>/dev/null; do
    sleep "${hb}"
    waited=$((waited + hb))
    kill -0 "$pid" 2>/dev/null || break
    local now need
    need=0
    if [[ -s "${dest}/.hf_gguf_plan" ]]; then
      read -r need _ <"${dest}/.hf_gguf_plan" || true
    fi
    [[ "${need}" =~ ^[0-9]+$ ]] || need=0
    now="$(du -sb "${dest}" 2>/dev/null | cut -f1 || true)"
    [[ -n "${now}" ]] || now="${prev}"
    # Bytes landed (incomplete files included) with a rate and an ETA, so the
    # log answers "what is happening after 10 minutes" the way a du watch does.
    # A stalled window is reported as a stall rather than silence: the average
    # rate keeps the ETA alive.
    if ((now > prev)); then
      stall=0
    else
      stall=$((stall + hb))
    fi
    if ((need == 0)); then
      printf '%s [hb] %ss elapsed, resolving the revision in %s\n' \
        "${pfx}" "${waited}" "${dest}"
    else
      printf '%s [hb] %ss elapsed, %s in %s\n' \
        "${pfx}" "${waited}" \
        "$(awk -v now="${now}" -v base="${baseline}" -v need="${need}" -v p="${prev}" \
          -v hb="${hb}" -v t="${waited}" -v stall="${stall}" '
          function hms(sec) {
            if (sec >= 3600) return sprintf("%dh%02dm", int(sec / 3600), int(sec / 60) % 60)
            if (sec >= 60) return sprintf("%dm%02ds", int(sec / 60), int(sec) % 60)
            return sprintf("%ds", int(sec))
          }
          BEGIN {
            gib = 1073741824; mib = 1048576
            done = now - base; if (done < 0) done = 0
            win = (now - p) / hb
            avg = (t > 0) ? done / t : 0
            # A reused shard is hardlinked after the fetch, so the last beats can
            # read over the target; the bar itself stops at the target.
            shown = done; if (shown > need) shown = need
            pct = shown * 100 / need; if (pct > 100) pct = 100
            s = sprintf("%.1f/%.1f GiB (%.1f%%)", shown / gib, need / gib, pct)
            if (stall > 0) s = s sprintf(", stalled %ds", stall)
            s = s sprintf(" at %.1f MB/s", win / mib)
            if (need > shown) {
              r = win > 0 ? win : avg
              if (r > 0) s = s sprintf(", ETA %s", hms((need - shown) / r))
              if (avg > win + 1) s = s sprintf(" (avg %.1f MB/s)", avg / mib)
            }
            print s
          }')" "${dest}"
    fi
    prev="${now}"
  done
  local rc=0
  wait "$pid" || rc=$?
  # The plan file is only for the beat above; it is rewritten on the next run.
  rm -f "${dest}/.hf_gguf_plan" 2>/dev/null || true
  return "$rc"
}
