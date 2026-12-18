# llm-adapter

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25397381.svg)](https://doi.org/10.5281/zenodo.25397381)

Paper: [Modular Mixture-of-Experts Agents and Continual Learning Loops for
Enterprise Information Systems](https://doi.org/10.5281/zenodo.25397381) (Zenodo
preprint, DOI 10.5281/zenodo.25397381).

LoRA adapters for [sward](https://github.com/swardbase) models, produced by a
continuously running retraining loop.

The loop starts from monitoring production sessions: it surfaces the recurring
errors a model makes when it uses in-house custom tools and vector RAG — wrong
flags, wrong targets, malformed calls, off-contract output. Sessions are
classified into domains, the domains are ranked, and a human approves the domain
mix that the next adapter trains on. Each adapter then runs the same path: build
the dataset, train, evaluate against a frozen suite, and a human approves the
release to production — then the cycle starts again. The fix lives in the model's
weights instead of a growing static prompt, so one adapter can serve an
interactive agent, a support chat, or any surface that relies on the same tools.

**One adapter — one folder — one base model.** The number of tools or domains an
adapter covers is a property of the adapter, not of the layout. Every folder ships
the evidence that justifies it — the frozen task suite, dataset hashes, the eval
report, and the memory numbers of the run that produced it.

## Headline result

The first adapter, [`qwen4-35b-lora`](qwen4-35b-lora/), teaches `Qwen4-35B-A3B`
to emit the correct `glab` command under a frozen tool-calling contract. Measured
on the **same served build** (UD-Q4_K_XL) and the **same frozen harness**, the
unadapted control matches the expected command on **31.58% (EN) / 10.53% (RU)**
of responses; the adapted model reaches **92.11% / 94.74%**, with 100% valid
tool calls and every task consistent across repetitions.

A true hold-out probe on combinations never trained shows the gain generalizes:
**94.74% / 97.37%** on unseen entities and phrasings within trained task types,
dropping to 55.56% / 66.67% on task shapes absent from training. Every number is
quoted with its suite and build in
[qwen4-35b-lora/README.md](qwen4-35b-lora/README.md).

## Adapters

| Adapter                             | Base model                         | Trained contract      | Result (EN/RU, same build)    | Status                              |
| ----------------------------------- | ---------------------------------- | --------------------- | ----------------------------- | ----------------------------------- |
| [`qwen4-35b-lora`](qwen4-35b-lora/) | `Qwen4-35B-A3B` (bnb-4bit, pinned) | OpenCode `shell` tool | 31.58/10.53 → **92.11/94.74** | trained, served, evaluated; holdout |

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

# 5. Optional: hold-out generalization probe against a served adapter
GLAB_EVAL_MODEL=<served-lora-id> python qwen4-35b-lora/lora-eval/probe_holdout.py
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
  lora-eval/                  adapter evaluation + hold-out probe, reports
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
