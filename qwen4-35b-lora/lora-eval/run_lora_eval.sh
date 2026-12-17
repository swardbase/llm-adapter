#!/usr/bin/env bash
# Score an adapter (and, for the control, the unadapted base) with the frozen
# harness in ../glab-eval. This script only configures the harness; tasks, the
# chat template, the scoring rules and the contract bytes all stay frozen there.
#
# Required:
#   ADAPTER_DIR   directory holding the adapter (served as a LoRA module)
# Optional:
#   EVAL_MODE     shell (default) - the production OpenCode tool contract
#   EVAL_REPS     independent runs to execute (default 3)
#   EVAL_LANGS    en ru (default both)
#   EVAL_ENDPOINT base URL of the OpenAI-compatible server (default 127.0.0.1:8000)
#   EVAL_MODEL_ID served model id, including the LoRA module name
#   ARTIFACTS_DIR where to copy the run reports (default ./out)
set -euo pipefail
cd "$(dirname "$0")/../glab-eval"

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

: "${ADAPTER_DIR:?ADAPTER_DIR is required}"
mode="${EVAL_MODE:-shell}"
reps="${EVAL_REPS:-3}"
langs="${EVAL_LANGS:-en ru}"
endpoint="${EVAL_ENDPOINT:-http://127.0.0.1:8000/v1}"
model_id="${EVAL_MODEL_ID:-qwen4-35b-lora}"
out="${ARTIFACTS_DIR:-$(pwd)/out}"

[ -d "$ADAPTER_DIR" ] || { log "ADAPTER_DIR does not exist: $ADAPTER_DIR"; exit 1; }
mkdir -p "$out"
log "adapter=$ADAPTER_DIR endpoint=$endpoint model=$model_id mode=$mode reps=$reps langs=$langs"

export GLAB_EVAL_ENDPOINT="$endpoint"
export GLAB_EVAL_MODEL="$model_id"
[ -n "${EVAL_API_KEY:-}" ] && export GLAB_EVAL_API_KEY="$EVAL_API_KEY"

copied=()
for rep in $(seq 1 "$reps"); do
  for lang in $langs; do
    suite="adapter-$lang"
    [ "$lang" = en ] || suite="adapter-$lang"
    log "run suite=$suite rep=r$rep"
    result=$(GLAB_EVAL_LANG="$lang" GLAB_EVAL_SUITE="$suite" ./run_baseline.sh --mode "$mode" --rep "r$rep")
    printf '%s\n' "$result"
    run_id=$(printf '%s\n' "$result" | sed -n 's/^run_id=\([^ ]*\).*/\1/p' | tail -n 1)
    [ -n "$run_id" ] || { log "no run_id for suite=$suite rep=r$rep"; exit 1; }
    cp -r "results/$run_id" "$out/"
    copied+=("$run_id")
  done
done

for lang in $langs; do
  pattern="results/adapter-$lang-2*0-r*"
  # shellcheck disable=SC2086
  if uv run python score.py --aggregate $pattern; then
    mv results/aggregate.json "$out/aggregate-$lang.json"
    log "aggregate written: $out/aggregate-$lang.json"
  else
    log "FAILED to aggregate adapter-$lang"
    exit 1
  fi
done
printf 'runs: %s\n' "${copied[*]}"
