#!/usr/bin/env bash
# Baseline: unadapted base model under the frozen OpenCode shell contract,
# against the locally served model (no training GPU). 38 tasks x 3 repeats x
# 3 reps, both languages. See model-eval/config.base-local.yaml.
set -uo pipefail
cd "$(dirname "$0")/../qwen4-35b-lora/glab-eval" || exit 1

export GLAB_EVAL_CONFIG=../model-eval/config.base-local.yaml
export GLAB_EVAL_API_KEY="${LOCAL_STRATA_API_KEY:?LOCAL_STRATA_API_KEY is required}"

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

rm -rf results/smoke-*

for rep in r1 r2 r3; do
  for lang in en ru; do
    if [ "$lang" = en ]; then suite=base-local; else suite=base-local-ru; fi
    log "start suite=$suite rep=$rep"
    if GLAB_EVAL_LANG="$lang" GLAB_EVAL_SUITE="$suite" ./run_baseline.sh --rep "$rep" 2>&1; then
      log "done  suite=$suite rep=$rep"
    else
      log "FAIL  suite=$suite rep=$rep exit=$?"
    fi
  done
done

log "aggregate"
# score.py --aggregate always writes glab-eval/results/aggregate.json; move it
# out so the suite-level file is the only copy that gets committed.
if uv run python score.py --aggregate results/base-local-2026*-r*; then
  mv results/aggregate.json ../model-eval/results/base-local-en.aggregate.json
  log "aggregate en -> model-eval/results/base-local-en.aggregate.json"
else
  log "FAIL aggregate en"
fi
if uv run python score.py --aggregate results/base-local-ru-2026*-r*; then
  mv results/aggregate.json ../model-eval/results/base-local-ru.aggregate.json
  log "aggregate ru -> model-eval/results/base-local-ru.aggregate.json"
else
  log "FAIL aggregate ru"
fi
log "all done"
