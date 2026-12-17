# Adapter-free control suites

Every suite here reuses the frozen harness in `../glab-eval/` through
`GLAB_EVAL_CONFIG`: tasks, docs snapshots, the chat template and the scoring
rules always come from there. Only the endpoint differs. This keeps a control
number and an adapter number comparable — and makes it obvious when they are
not, because the run manifest carries the harness `config_hash`.

## `config.base-local.yaml` — the convenient control

The unadapted model served on a workstation (no training GPU involved), so a
control run never competes with training for the 24 GiB card:

```sh
cd ../glab-eval
export GLAB_EVAL_CONFIG=../model-eval/config.base-local.yaml
export GLAB_EVAL_API_KEY="$LOCAL_STRATA_API_KEY"   # never committed
GLAB_EVAL_LANG=en GLAB_EVAL_SUITE=base-local   ./run_baseline.sh --rep r1
GLAB_EVAL_LANG=ru GLAB_EVAL_SUITE=base-local-ru ./run_baseline.sh --rep r1
```

Or run all six (3 reps x 2 languages) with
`../../scripts/run_baseline_local.sh`, which also writes the aggregates here.

**Quote it as what it is.** This endpoint serves a GGUF/IQ3_XXS quantization of
the same weights, not the bnb-4bit build that training uses. It answers "what
does the base model do with the production `shell` contract". For a
same-build control, serve the pinned bnb-4bit build (or the same GGUF export on
both sides) next to the adapter on the GPU host and run
`../lora-eval/run_lora_eval.sh` without the adapter module.

`model_root: null` and `vllm_version: null` opt out of the vLLM-specific
preflight identity checks: this server exposes no `/version`, and its
`/v1/models` entries carry no root field.

## Results layout

```text
results/
  base-local-en.aggregate.json     one file per language, produced by score.py --aggregate
  base-local-ru.aggregate.json
```

Raw per-run directories live in `../glab-eval/results/` (the harness writes
there). Each run's `manifest.json`, `metrics.json`, `report.md`,
`stability.json` and `training_handoff.json` **are** committed — a few KB per
run, task ids and hashes only — so a number in this README can be attributed to
a `config_hash`, a served build and a timestamp without access to any private
runner. `responses.jsonl` and `failures.jsonl` (verbatim model output) are not:
they are gitignored and travel as CI artifacts.

`manifest.json` therefore records `endpoint: http://host.containers.internal:8080/v1`
plus the served quantization id. That is a podman-internal alias, not real
infrastructure, and it is what makes the control reproducible: the file names the
build that produced the numbers.

## Writing a new suite

Copy `config.base-local.yaml`, change `endpoint` only, keep
`runtime.mode: "shell"` and the `shell_mode` paths, and give the suite a name
that says which build it is. Add a short section above stating exactly what the
numbers may and may not be compared against.
