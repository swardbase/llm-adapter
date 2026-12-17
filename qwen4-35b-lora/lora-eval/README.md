# Adapter evaluation

`glab-eval/` stays the frozen harness: tasks, docs snapshots, chat template,
scoring rules. This directory only configures it for an adapter and collects
the reports, so a scored number always names the harness version it came from.

```sh
ADAPTER_DIR=/workspace/artifacts/runs/<train-run>/adapter \
EVAL_ENDPOINT=http://127.0.0.1:8000/v1 \
EVAL_MODEL_ID=qwen4-35b-lora \
ARTIFACTS_DIR=/workspace/artifacts/runs/<eval-run> \
bash lora-eval/run_lora_eval.sh
```

Three independent runs per language by default (`EVAL_REPS=3`,
`EVAL_LANGS="en ru"`). `aggregate-<lang>.json` in the output directory is the
number to quote; the per-run directories carry `manifest.json`,
`responses.jsonl`, `metrics.json` and `report.md`.

The adapter must be served as a LoRA module next to the unchanged base model,
so the control and the adapter differ by exactly one thing. For the
adapter-free control on a machine that is not the training GPU, see
`../model-eval/config.base-local.yaml`.
