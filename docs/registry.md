# Adapter registry and handoff

An adapter is one component of the agent system, so it is registered the way any
other component is: what it is built from, what it was measured against, when,
what it is allowed to do, and how to get rid of it. This file is the template and
the rules; the filled entries live next to each adapter.

## What an entry must contain

| Field              | Content                                                                                  | Source of truth                            |
| ------------------ | ---------------------------------------------------------------------------------------- | ------------------------------------------ |
| `id`, `version`    | adapter directory name + release tag                                                     | git tag                                    |
| `base_model`       | repo id **and git revision**                                                             | `assets.lock.json`                         |
| `served_build`     | the exact artifact the endpoint serves (GGUF file + quantization, or the merged weights) | run manifest                               |
| `adapter`          | LoRA rank/alpha/dropout, target modules, trainable parameter count                       | `run_manifest_train.json`                  |
| `dataset`          | per-file sha256, row counts, split file                                                  | `train/data/**/dataset_manifest.json`      |
| `contract`         | sha256 of the system prompt and tool schema                                              | dataset manifests + run manifest           |
| `harness`          | `config_hash` of the frozen evaluation config                                            | run manifest                               |
| `eval`             | pass rate per language per rep, plus the control (unadapted) numbers from the same build | `model-eval/results/`, `lora-eval/out/`    |
| `encoding`         | tokenizer/serving prompt-token parity: tasks compared, exact matches, max abs delta      | `train/tokenizer-parity.json`              |
| `memory`           | peak VRAM, peak host RSS, offloaded layers, seconds per step                             | `run_manifest_probe.json` / train manifest |
| `date`, `operator` | when the run happened and under which CI run id                                          | CI run URL                                 |
| `scope`            | what the adapter is allowed to do, and what must not be expected of it                   | adapter README `Known limits`              |
| `rollback`         | how to return to the unadapted model                                                     | serving config (drop the LoRA module)      |

If a field is unknown, write `unknown` rather than omitting it. An entry that
cannot name its base revision or its harness hash is not a registered adapter.

## Comparability rule

A number is only comparable to another number produced by the same harness
`config_hash` and the same served build. When a control and an adapter differ in
quantization, both must be stated, and the comparison belongs in a note, not in a
headline.

## qwen4-35b-lora — current entry

```yaml
id: qwen4-35b-lora
version: null                     # no release tagged yet
base_model:
  repo: unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit
  revision: ab5757d473d6c4ee62dcbc32548598455d557ecc
served_build: unknown             # GGUF export untested for Qwen4
adapter:
  r: 16
  alpha: 16
  dropout: 0
  target_modules: [q_proj, k_proj, v_proj, o_proj, in_proj_qkv, in_proj_z, out_proj]
  trainable: unknown              # recorded by train/run_probe.sh
dataset:
  files: train/data/**/dataset_manifest.json
  rows: 564                       # tasks 180+180, url 66+66, ext 36+36
  split: train/data/handoff/reference-split.json
contract:
  system_prompt_and_tool_sha256: in train/data/tasks/shell/*/dataset_manifest.json
harness:
  config_hash_en: "37def9ec"
  config_hash_ru: "d3ad0b93"
encoding:                       # pinned tokenizer vs serving counts, 2026-12-17
  reference: train/tokenizer-parity.json
  tasks_compared: 76
  exact_matches: 76
  max_abs_delta: 0
eval:
  control:                        # unadapted, suite base-plain/base-plain-ru, 2026-12-18, 228 responses
    en: {pass_rate: 0.3158, valid_shell_call: 1.0, command_match: 0.3158}
    ru: {pass_rate: 0.1579, valid_shell_call: 1.0, command_match: 0.1579}
    served_build: Qwen4-35B-A3B GGUF IQ3_XXS (not the training build - see model-eval/README.md)
  adapter: null                   # trained 2026-12-17, evaluation pending (LoRA serving path unconfirmed)
memory:
  probe: null                     # run train/run_probe.sh on the GPU host
date: null
scope: read-only GitLab CLI commands through the frozen minimal shell contract (neutral system prompt + single shell tool)
rollback: serve the base model without the LoRA module
```
