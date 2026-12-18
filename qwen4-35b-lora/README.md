# qwen4-35b-lora

LoRA adapter that makes `Qwen4-35B-A3B` follow the production OpenCode **`shell`
tool contract** on GitLab CLI work: one read-only `shell` call with a
`{"command": ...}` argument, chosen correctly from a 5.6k-token system prompt.

| Field         | Value                                                                                         |
| ------------- | --------------------------------------------------------------------------------------------- |
| Base model    | `unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit` @ `ab5757d473d6c4ee62dcbc32548598455d557ecc`         |
| Quantization  | bnb-4bit: NF4 routed experts, FP8 engram, BF16 elsewhere (45.4 GB on disk)                    |
| Adapter       | LoRA r=16 α=16 dropout=0, attention only: `q,k,v,o,in_proj_qkv,in_proj_z,out_proj`            |
| Frozen        | router, routed experts, shared expert, engram, vision stack                                   |
| Contract      | OpenCode `shell` tool + system prompt, pinned bytes (`train/data/contracts/opencode/`)        |
| Training data | 564 rows, EN/ru, three generated families (`train/data/README.md`)                            |
| Eval          | frozen 38-task benchmark + 47-row holdout probe, EN + RU, 3 reps (`glab-eval/`, `lora-eval/`) |
| Status        | adapter trained, exported, served and evaluated on the pinned build; holdout measured         |

## Baseline (unadapted, IQ3_XXS reference)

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
evaluation contract above is far smaller. The adapter transfers to it: 0.9211
(EN) / 0.9474 (RU) under this neutral contract (Results below). Rates are
reproducible: identical across all three repetitions at `temperature=0`.

**Tokenizer/serving parity: 76/76 tasks exact, max |Δ| = 0.** The pinned tokenizer
computes the same prompt token count the serving endpoint reported for every
frozen task, in both languages (`train/tokenizer-parity.json`, gate:
`train/tokenizer_parity.py`). Without this, a QLoRA run would train on a token
stream the server never produces — Qwen4's Chat Encoding makes the old
rendered-template parity check meaningless
([../docs/encoding-gate.md](../docs/encoding-gate.md)).

This control runs on a locally served IQ3_XXS quantization, not on the bnb-4bit
training build — see `model-eval/README.md` for what may and may not be compared
against it. The same-build control and the adapter are measured on the pinned
UD-Q4_K_XL build below.

## Results on the pinned build (UD-Q4_K_XL)

Control and adapter are served from the **same** `UD-Q4_K_XL` GGUF build
(`core-nightly-2026.12.14`) with identical serving config (llama-server `--lora`,
`--n-cpu-moe 99`, expert layers in host RAM) and the frozen harness
(`config_hash` `37def9ec` EN / `d3ad0b93` RU), neutral contract, `temperature=0`,
3 repetitions. The numbers are comparable; each is quoted with its suite and build.

Benchmark (38 tasks x 3 reps = 114 responses per language):

| Language | Control pass | Adapter pass | Valid `shell` call | Tasks passing all reps |
| -------- | -----------: | -----------: | -----------------: | ---------------------: |
| en       |       0.3158 |       0.9211 |             1.0000 |         12 -> 35 of 38 |
| ru       |       0.1053 |       0.9474 |             1.0000 |          4 -> 36 of 38 |

Runs: control `base-plain-20261218T122824Z-37def9ec-r1` /
`base-plain-ru-20261218T123120Z-d3ad0b93-r1`; adapter
`adapter-en-20261218T131545Z-37def9ec-r1` /
`adapter-ru-20261218T131658Z-d3ad0b93-r1`. All 38 tasks are consistent across
repetitions in every run (no flaky tasks). The adapter's residual errors are
command-selection only (EN: 6 wrong-command + 3 wrong-repo-target; RU: 3 + 3),
concentrated in the `api` category (pass 0.7143 in both languages).

Two caveats travel with these numbers: training used the bnb-4bit build while
serving uses UD-Q4_K_XL (cross-quantization; the numbers describe the served
build), and the adapter was trained on the OpenCode contract (~5.6k tokens) but
evaluated here on the neutral contract — the transfer is measured, not assumed.

### Holdout probe (generalization)

The benchmark tasks are trained via paraphrases: the exact eval prompts are
never trained, but each task's target command is seen during training. The
benchmark is therefore a wording hold-out, not a task hold-out. The dedicated
probe (`lora-eval/probe_holdout.py`, same request path as the harness) scores
the never-trained hold-out rows — 47 per language, zero prompt overlap with
training:

| Suite    | Holds out                                             |     EN |     RU |
| -------- | ----------------------------------------------------- | -----: | -----: |
| url (38) | new project + phrasing + entities, trained task types | 0.9474 | 0.9737 |
| ext (9)  | task shapes absent from training (3 shapes)           | 0.5556 | 0.6667 |

Generalization within trained task types is at benchmark level; on unseen task
shapes it drops. Failure diagnosis (`lora-eval/probes/probe-20261218T135743Z/
diagnosis.json`): 5 of the 10 failures flip on re-send (temp-0 serving is not
bit-deterministic, so the rates above are conservative); the 5 systematic
failures are fine-grained command-selection errors — `release get` instead of
`release view`, `ci output` instead of `ci trace`, a dropped `repository/`
API-path segment.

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
GLAB_EVAL_MODEL=<served-lora-id> python lora-eval/probe_holdout.py    # holdout probe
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
  its control and adapter measurements.
- The `tasks/shell` mix encodes an older failure split (22 tasks x 6 paraphrases,
  16 tasks x 3); the neutral-contract baseline now passes 12 (EN) / 6 (RU) tasks,
  so the split and the 3-to-6 paraphrase coverage warrant review
  (`train/data/README.md`).
- Expert-stack LoRA (`TRAIN_EXPERT_LORA=1`) is implemented but unprobed; treat
  it as an ablation, not the default.
- Serving is tested (fused GGUF export loads via `--lora`), but the export path
  relies on a conversion-time patch for llama.cpp issue #33843 (base has fused
  `attn_qkv_gate`, the adapter has separate halves); the upstream merge would
  remove the patch.
- The holdout probe covers the glab domain only, and its `ext` family has just
  3 unseen task shapes — task-shape generalization is measured narrowly.

Related: [../docs/encoding-gate.md](../docs/encoding-gate.md),
[../docs/reproducibility.md](../docs/reproducibility.md),
[../docs/data-provenance.md](../docs/data-provenance.md),
[../docs/registry.md](../docs/registry.md)
