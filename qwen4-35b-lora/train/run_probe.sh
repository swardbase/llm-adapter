#!/usr/bin/env bash
# Memory/feasibility probe: load the pinned 45.4 GB base, attach attention-only
# LoRA, run a couple of steps at a staged sequence length, and write the
# measurements next to the run manifest. This is the step that decides whether
# the training config is possible on one 24 GiB GPU with host-RAM offload.
set -euo pipefail
cd "$(dirname "$0")/.."

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

# Staged lengths: the published Unsloth numbers stop at 1024-2048, while shell
# rows are ~5.6k prompt tokens, so the long regime is measured, not assumed.
read -r -a stages <<<"${PROBE_STAGES:-2048 4096 8192}"
steps=${PROBE_STEPS:-2}
export TRAIN_MODE=probe
export TRAIN_STEPS="$steps"
# Loading 45.4 GB from the hub mid-probe would hide a cache problem behind a long
# download, and the numbers would describe a different build.
export TRAIN_LOCAL_ASSETS="${TRAIN_LOCAL_ASSETS:-1}"

bash train/install_deps.sh

summary="${ARTIFACTS_DIR:-.}/probe_summary.txt"
mkdir -p "$(dirname "$summary")"
: >"$summary"
for length in "${stages[@]}"; do
  log "probe max_seq_length=$length steps=$steps"
  if TRAIN_MAX_SEQ_LENGTH="$length" python train/train_qwen4.py --mode probe 2>&1 |
    tee -a "$summary"; then
    log "probe OK max_seq_length=$length"
  else
    rc=$?
    log "probe FAILED max_seq_length=$length rc=$rc (see $summary)"
    printf 'first failing stage: %s\n' "$length" >>"$summary"
    exit "$rc"
  fi
done
log "probe summary: $summary"
grep -E 'peak_vram_bytes|peak_host_rss_kb|seconds_per_step|max_seq_length=' "$summary" || true
