# qwen4-35b-lora

LoRA adapter that teaches `Qwen4-35B-A3B` to emit the correct `glab` command under
a frozen tool-calling contract. It is trained on the OpenCode `shell` contract
(a ~5.6k-token system prompt) and measured here on the smaller **neutral**
contract, where the transfer holds.

On the **same served build** (UD-Q4_K_XL) and the **same frozen harness**, the
unadapted control matches the expected command on **31.58% (EN) / 10.53% (RU)** of
responses; the adapted model reaches **92.11% / 94.74%**, with 100% valid `shell`
calls and every task consistent across repetitions. A true hold-out probe on
combinations never trained shows the gain generalizes to unseen entities and
phrasings within trained task types (**94.74% / 97.37%**), dropping on task shapes
absent from training (55.56% / 66.67%).

| Field        | Value                                                                                 |
| ------------ | ------------------------------------------------------------------------------------- |
| Base model   | `unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit` @ `ab5757d473d6c4ee62dcbc32548598455d557ecc` |
| Quantization | bnb-4bit: NF4 routed experts, FP8 engram, BF16 elsewhere (45.4 GB on disk)            |
| Adapter      | LoRA r=16 α=16 dropout=0, attention only: `q,k,v,o,in_proj_qkv,in_proj_z,out_proj`    |
| Frozen       | router, routed experts, shared expert, engram, vision stack                           |
| Trained on   | OpenCode `shell` contract, pinned bytes (~5.6k tokens); 564 synthetic rows, EN/RU     |
| Evaluated on | frozen 38-task benchmark + 47-row hold-out probe, neutral contract, EN + RU, 3 reps   |
| Served on    | UD-Q4_K_XL GGUF (`core-nightly-2026.12.14`), llama-server `--lora`, `--n-cpu-moe 99`  |

## Results

### Benchmark — same build, same harness

Control and adapter are served from the **same** UD-Q4_K_XL GGUF build with
identical serving config and the frozen harness (`config_hash` `37def9ec` EN /
`d3ad0b93` RU), neutral contract, `temperature=0`, 3 repetitions (38 tasks × 3 =
114 responses per language). The numbers are comparable; each is quoted with its
suite and build.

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

### Hold-out probe — generalization

The benchmark tasks are trained via paraphrases: the exact eval prompts are never
trained, but each task's target command is seen. The benchmark is therefore a
**wording hold-out, not a task hold-out**. The dedicated probe
(`lora-eval/probe_holdout.py`, same request path as the harness) scores the
never-trained hold-out rows — 47 per language, zero prompt overlap with training:

| Suite    | Holds out                                             |     EN |     RU |
| -------- | ----------------------------------------------------- | -----: | -----: |
| url (38) | new project + phrasing + entities, trained task types | 0.9474 | 0.9737 |
| ext (9)  | task shapes absent from training (3 shapes)           | 0.5556 | 0.6667 |

Generalization within trained task types is at benchmark level; on unseen task
shapes it drops. Failure diagnosis
(`lora-eval/probes/probe-20261218T135743Z/diagnosis.json`): 5 of the 10 failures
flip on re-send (`temperature=0` serving is not bit-deterministic, so the rates
above are conservative); the 5 systematic failures are fine-grained
command-selection errors — `release get` instead of `release view`, `ci output`
instead of `ci trace`, a dropped `repository/` API-path segment.

## How it is verified

**Encoding parity — the numbers are meaningful.** The pinned tokenizer computes the
same prompt token count the serving endpoint reported for every frozen task, in
both languages: **76/76 tasks exact, max |Δ| = 0** (`train/tokenizer-parity.json`,
gate `train/tokenizer_parity.py`). Without this a QLoRA run would train on a token
stream the server never produces; Qwen4's Chat Encoding makes the old
rendered-template parity check meaningless
([../docs/encoding-gate.md](../docs/encoding-gate.md)).

**Same-build control — numbers are comparable.** A control is only comparable to
the adapter if it shares the harness `config_hash` and the served build. The
earlier IQ3_XXS control (EN 0.3158 / RU 0.1579) was a different quantization; on
the pinned UD-Q4_K_XL build the control reads EN 0.3158 / RU **0.1053** — the RU
drop is a cross-quantization effect, which is why the same-build control is the
one quoted above. See `model-eval/README.md` for what may and may not be
compared across builds.

## Caveats and roadmap

Caveats that travel with the numbers above:

- **Cross-quantization.** Training used the bnb-4bit build; serving and all
  evaluation numbers use UD-Q4_K_XL. The numbers describe the served build.
- **Contract transfer.** Training used the OpenCode contract (~5.6k tokens);
  evaluation uses the neutral contract. The transfer is measured (0.9211 / 0.9474),
  not assumed — but it is a measured transfer, not training on the eval contract.
- **Hold-out scope.** The probe covers the glab domain only, and its `ext` family
  has just 3 unseen task shapes — task-shape generalization is measured narrowly.

Not done yet — roadmap, subject to change (variability), not commitments:

- **Shared-expert and expert-stack LoRA.** The current adapter is attention-only;
  the shared expert and routed experts are frozen. Targeting the shared expert
  (100% of tokens) and an expert-stack variant (`TRAIN_EXPERT_LORA=1`) are
  implemented or sketched but unprobed on this card — ablations, not defaults.
- **Preference learning.** The run is SFT-only. Hard negatives from escalations
  (DPO / GRPO) are part of the flywheel design, not yet exercised here.
- **Multi-domain.** One adapter, one domain. Domain routing, replay buffers and
  multi-LoRA serving are the next stage of the loop, not built yet.
- **Serving export.** The adapter is attached at serve time (`--lora`) with the
  LoRA halves fused at conversion (llama.cpp issue #33843); a full
  `merge_and_unload` export is an alternative path, not what is shipped here.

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
GLAB_EVAL_MODEL=<served-lora-id> python lora-eval/probe_holdout.py    # hold-out probe
```

The probe stages `max_seq_length` 2048 / 4096 / 8192 and records peak VRAM, peak
host RSS and seconds per step. Training refuses to start until `TRAIN_MODE=check`
passes, and `run_train_qwen4.sh` runs the check itself first.

## Memory expectations

45.4 GB of weights cannot sit in 24 GiB of VRAM. The recipe is host-RAM offload
(`offload_layers="auto"`, batch size 1, gradient checkpointing, 8-bit Adam), and
the probe exists because published numbers for this model stop at 1024-2048 tokens
while this contract needs ~5.6k. Do not plan a training run from anyone's
benchmark but the probe's own; the run manifest carries the measurements.

Related: [../docs/encoding-gate.md](../docs/encoding-gate.md),
[../docs/reproducibility.md](../docs/reproducibility.md),
[../docs/data-provenance.md](../docs/data-provenance.md),
[../docs/registry.md](../docs/registry.md)
