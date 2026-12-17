#!/usr/bin/env bash
# Train the qwen4-35b-lora adapter on the shell-only mix. Expects the pinned
# base model in the asset cache (scripts/fetch_assets.sh) and the artifacts
# volume mounted at $ARTIFACTS_DIR.
set -euo pipefail
cd "$(dirname "$0")/.."

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

export TRAIN_MODE=train
: "${ARTIFACTS_DIR:?ARTIFACTS_DIR must point at the run directory}"
# Refuse to start a multi-hour run from a half-populated cache.
export TRAIN_LOCAL_ASSETS="${TRAIN_LOCAL_ASSETS:-1}"

log "phase=check"
python train/train_qwen4.py --mode check

log "phase=train"
bash train/install_deps.sh
python train/train_qwen4.py --mode train

log "phase=done"
ls -la "$ARTIFACTS_DIR"
