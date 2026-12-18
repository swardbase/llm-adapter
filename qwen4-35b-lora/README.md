# qwen4-35b-lora

LoRA adapter that makes `Qwen4-35B-A3B` follow the production OpenCode **`shell`
tool contract** on GitLab CLI work: one read-only `shell` call with a
`{"command": ...}` argument, chosen correctly from a 5.6k-token system prompt.

| Field         | Value                                                                                  |
| ------------- | -------------------------------------------------------------------------------------- |
| Base model    | `unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit` @ `ab5757d473d6c4ee62dcbc32548598455d557ecc`  |
| Quantization  | bnb-4bit: NF4 routed experts, FP8 engram, BF16 elsewhere (45.4 GB on disk)             |
| Adapter       | LoRA r=16 α=16 dropout=0, attention only: `q,k,v,o,in_proj_qkv,in_proj_z,out_proj`     |
| Frozen        | router, routed experts, shared expert, engram, vision stack                            |
| Contract      | OpenCode `shell` tool + system prompt, pinned bytes (`train/data/contracts/opencode/`) |
| Training data | 564 rows, EN/ru, three generated families (`train/data/README.md`)                     |
| Eval          | frozen 38-task suite, EN + RU, 3 reps each (`glab-eval/`)                              |
| Status        | baseline + tokenizer parity + probe + training measured; adapter evaluation pending    |

## Baseline (unadapted, measured in this repository)

Suite `base-plain` / `base-plain-ru`, harness `config_hash` `37def9ec` (EN) / `d3ad0b93` (RU),
2026-12-18, 228 responses (3 repeats x 38 tasks x 2 languages), `temperature=0`,
`mode=shell`, neutral contract prompt (`train/data/contracts/plain/`):

| Language | Pass rate | Valid `shell` call | Command match |
| -------- | --------: | -----------------: | ------------: |
| en       |    0.3158 |             1.0000 |        0.3158 |
| ru       |    0.1579 |             1.0000 |        0.1579 |

What that means: under the neutral contract the model emits a well-formed `shell`
call in every response and renders the requested command on 31.58% (EN) / 15.79%
(RU) of responses, consistently across repetitions. The residual failures are
command-selection errors (invalid flags, wrong repo target, wrong command), not
reactions to the prompt. This replaces an earlier baseline that scored the model's
reaction to a bloated OpenCode-harness prompt and reported Pass@1 0.00.

The adapter was trained on the OpenCode contract prompt, **5584–5605 tokens**
(mean 5591.6), so `max_seq_length` has to leave room above it; the neutral
evaluation contract above is far smaller. Whether the adapter transfers to it is
the pending transfer test. Rates are reproducible: identical across all three
repetitions at `temperature=0`.

**Tokenizer/serving parity: 76/76 tasks exact, max |Δ| = 0.** The pinned tokenizer
computes the same prompt token count the serving endpoint reported for every
frozen task, in both languages (`train/tokenizer-parity.json`, gate:
`train/tokenizer_parity.py`). Without this, a QLoRA run would train on a token
stream the server never produces — Qwen4's Chat Encoding makes the old
rendered-template parity check meaningless
([../docs/encoding-gate.md](../docs/encoding-gate.md)).

This control runs on a locally served IQ3_XXS quantization, not on the bnb-4bit
training build — see `model-eval/README.md` for what may and may not be compared
against it.

## Run it

Paths below are relative to this directory; `scripts/` and `tools/` live one
level up.

```sh
../scripts/fetch_assets.sh                                # pinned, sha256-verified
../scripts/fetch_assets.sh --asset tokenizer_files        # 4.9 MB for the CPU gate
DEPS_PROFILE=cpu bash train/install_deps.sh
TRAIN_TOKENIZER_DIR=<cache-dir> python train/tokenizer_parity.py --mode verify
TRAIN_MODE=check python train/train_qwen4.py              # data + contract + lengths
bash train/run_probe.sh                                   # GPU: memory, staged lengths
bash train/run_train_qwen4.sh                             # GPU: train
ADAPTER_DIR=<run>/adapter ARTIFACTS_DIR=<eval> bash lora-eval/run_lora_eval.sh
```

The probe stages `max_seq_length` 2048 / 4096 / 8192 and records peak VRAM, peak
host RSS and seconds per step. Training refuses to start until
`TRAIN_MODE=check` passes, and `run_train_qwen4.sh` runs the check itself first.

## Memory expectations

45.4 GB of weights cannot sit in 24 GiB of VRAM. The recipe is host-RAM offload
(`offload_layers="auto"`, batch size 1, gradient checkpointing, 8-bit Adam), and
the probe exists because published numbers for this model stop at 1024-2048
tokens while this contract needs ~5.6k. Do not plan a training run from anyone's
benchmark but the probe's own; the run manifest carries the measurements.

## Known limits

- No adapter weights published yet — this directory describes the pipeline and
  its control measurement.
- The `tasks/shell` mix encodes an older failure split (22 tasks x 6 paraphrases,
  16 tasks x 3); the neutral-contract baseline now passes 12 (EN) / 6 (RU) tasks,
  so the split and the 3-to-6 paraphrase coverage warrant review
  (`train/data/README.md`).
- Expert-stack LoRA (`TRAIN_EXPERT_LORA=1`) is implemented but unprobed; treat
  it as an ablation, not the default.
- Serving handoff (GGUF export in `convert/`) is untested for Qwen4.

Related: [../docs/encoding-gate.md](../docs/encoding-gate.md),
[../docs/reproducibility.md](../docs/reproducibility.md),
[../docs/data-provenance.md](../docs/data-provenance.md),
[../docs/registry.md](../docs/registry.md)
