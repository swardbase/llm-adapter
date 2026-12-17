# llm-adapter

LoRA adapters for [sward](https://github.com/swardbase) agents: stable skills and
frozen tool contracts, trained on one 24 GB GPU.

Each adapter is a subdirectory. An adapter is not a chatbot — it teaches one
model one production tool contract, and it ships with the measurements that
justify it: the frozen task suite, the dataset hashes, the eval report, and the
memory numbers of the run that produced it.

## Adapters

| Adapter                             | Base model                         | Contract              | Status            |
| ----------------------------------- | ---------------------------------- | --------------------- | ----------------- |
| [`qwen4-35b-lora`](qwen4-35b-lora/) | `Qwen4-35B-A3B` (bnb-4bit, pinned) | OpenCode `shell` tool | baseline measured |

## What "frozen contract" means here

The model is trained and scored against the exact bytes the serving endpoint
sends: the system prompt and the tool schema are snapshotted, hashed, and
pinned, so a number in a report cannot come from a different prompt than the
one the agent uses.

## Quick start

```sh
# 1. Pin and verify the external artifacts (45.4 GB, cached, sha256-checked)
scripts/fetch_assets.sh

# 2. CPU-only gate (no GPU, no torch): datasets, contract hashes, tokenizer parity
scripts/fetch_assets.sh --asset tokenizer_files    # 4.9 MB, pinned, verified
DEPS_PROFILE=cpu bash qwen4-35b-lora/train/install_deps.sh
export TRAIN_TOKENIZER_DIR=<cache-dir>/<repo>/<revision>   # fetch_assets prints this
python qwen4-35b-lora/train/tokenizer_parity.py --mode verify
TRAIN_MODE=check python qwen4-35b-lora/train/train_qwen4.py

# 3. GPU: staged memory probe before any long run
bash qwen4-35b-lora/train/run_probe.sh

# 4. GPU: train, then evaluate against the frozen harness
bash qwen4-35b-lora/train/run_train_qwen4.sh
ADAPTER_DIR=<run>/adapter ARTIFACTS_DIR=<eval-run> bash qwen4-35b-lora/lora-eval/run_lora_eval.sh
```

Without a GPU, step 2 and the harness checks are still useful:

```sh
cd qwen4-35b-lora/glab-eval
uv run python validate_tasks.py
```

## Layout

```text
assets.lock.json              every external artifact, pinned by revision + sha256
scripts/fetch_assets.sh       idempotent, verified, refuses anything unpinned
tools/scan_secrets.py         CI gate: credential shapes, PII, identifier pack
docs/                         sources and pins, provenance, encoding gate, runner
                              setup, registry
qwen4-35b-lora/
  glab-eval/                  frozen harness: 38 tasks (en/ru), scoring, docs snapshots
  train/                      dataset builder + validator, Qwen4 trainer, probe,
                              tokenizer/serving parity gate
  lora-eval/                  adapter evaluation configuration and reports
  model-eval/                 adapter-free control runs on other endpoints
  convert/                    GGUF export for serving
```

## Reproducibility

Nothing is fetched implicitly. Model weights, tokenizer files and documentation
snapshots are pinned by revision and sha256 in `assets.lock.json` and
`docs/sources.json`; the Python environment resolved in a container is recorded
as `env.txt` in every run artifact; run manifests carry the dataset and contract
hashes. See [docs/reproducibility.md](docs/reproducibility.md).

## Development

Workflows: `pr.yml` (formatting, dataset validation, secret scan, task
validation), `gpu.yml` (probe / train / eval on a self-hosted runner),
`release.yml` (tagged artifact + checksums). Runner setup is in
[docs/ci-runner.md](docs/ci-runner.md).

Agent-facing instructions live in [AGENTS.md](AGENTS.md).

## License

MIT, see [LICENSE](LICENSE).
