---
base_model: unsloth/Qwen4-35B-A3B
library_name: transformers
tags:
- unsloth
- bitsandbytes
- 4-bit
- moe
---

# Qwen4-35B-A3B, Unsloth bnb-4bit, routed experts only (FP8 n-gram table)

Pre-quantized for Unsloth: `FastLanguageModel.from_pretrained(..., load_in_4bit = True)` loads it without quantizing at load time. LoRA training works, routed-expert LoRA included. Testing build.

Size: 45.4 GB (bf16 source: 113.7 GB).

## What is quantized

| Part                                                                                                                                                               | Storage                                                                                          |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------ |
| Routed MoE experts of the 40 decoder layers (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`)                                                                  | bitsandbytes NF4, blocksize 64, double quant, stored as bare `Params4bit` expert stacks          |
| Engram / PLE n-gram table (`ple.ple_embedding.ngram_embedding.shard_*`)                                                                                            | FP8 (F8_E4M3 plus per-tensor `weight_scale`), taken verbatim from Qwen's official FP8 checkpoint |
| Full attention + QSA indexer, Gated DeltaNet, shared expert, router, norms, hyper-connections, PLE projections, `embed_tokens`, `lm_head`, vision tower, MTP layer | bf16, byte-identical to the source                                                               |

The expert codes are bit-identical to what Unsloth's on-the-fly `load_in_4bit` produces for those stacks. Nothing in the checkpoint pins bf16 compute: on a float16 GPU (T4), Unsloth dequantizes the experts to float16.

## Accuracy (wikitext-2 test, 64 x 1024 tokens, KLD of next-token distributions vs bf16)

| Model                                                                                               | Size     | PPL    | KLD mean | KLD p99 | Top-1 agreement |
| --------------------------------------------------------------------------------------------------- | -------- | ------ | -------- | ------- | --------------- |
| bf16 source                                                                                         | 113.7 GB | 8.5368 | -        | -       | -               |
| Experts-only NF4, bf16 n-gram table (`danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit-bf16ngram`)      | 65.9 GB  | 8.5764 | 0.0777   | 0.875   | 88.95%          |
| Experts-only NF4, FP8 n-gram table (`danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit`)                 | 45.4 GB  | 8.5710 | 0.0777   | 0.849   | 89.04%          |
| Unsloth default on-the-fly `load_in_4bit` (also quantizes attention, Gated DeltaNet, shared expert) | -        | 8.7840 | 0.1467   | 1.432   | 84.33%          |

- float16 compute (as on T4): PPL 8.582 with the FP8 table and 8.584 with the bf16 table. The largest activation is 406, far below the float16 limit.
- 10-step LoRA (attention + shared + routed experts, same seed and data): the final loss is 1.300 here, 1.278 for the bf16 model and 1.363 for the default on-the-fly 4-bit load.

## T4 results (fp16, 10 LoRA steps on q/k/v/o, then generation)

| Setup                         | Model            | Placement                          | Peak VRAM       | Host RAM                                           | s/step after warm-up | Losses vs bf16 model  |
| ----------------------------- | ---------------- | ---------------------------------- | --------------- | -------------------------------------------------- | -------------------- | --------------------- |
| Kaggle 2x T4 (31 GB RAM)      | FP8-table build  | 2 GPUs, 4 of 40 layers in host RAM | 12.3 / 13.3 GiB | 19.0 GiB peak                                      | 8.5 to 9.9           | within 0.03 per step  |
| Colab T4 high-RAM (51 GB RAM) | bf16-table build | 1 GPU, 25 of 40 layers in host RAM | 12.6 GiB        | 35.5 GiB peak, 22 GiB of it reclaimable file cache | 9.1 to 10.5          | within 0.034 per step |

- On a 16 GB T4 there is no room for LoRA on the expert stacks. Unsloth's `offload_layers = "auto"` planner keeps adapters on the attention / dense linears, so use `target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]` there.
- Kaggle's disk write cap is about 50 GB. The 45.4 GB FP8-table build downloads there; the 65.9 GB build does not fit.
- One model splits over both Kaggle T4s with `offload_layers = "auto"` on Unsloth 2026.12.9 or newer (`pip install -U unsloth unsloth_zoo`). On 2026-12-17 the Kaggle T4 x2 notebook ran end to end on 2026.12.9: 11.65 GB peak VRAM, 21.3 of 31.3 GB host RAM.

## Usage

```python
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(
    "danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit", load_in_4bit = True, max_seq_length = 2048,
    offload_layers = "auto",  # small GPUs: keep some decoder layers in host RAM
)
model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
```

`gate_proj` / `up_proj` / `down_proj` also attach LoRA to the routed expert stacks. Drop them on a 16 GB GPU.

Plain transformers + bitsandbytes cannot load the 4-bit expert stacks: it stops with a shape mismatch error. Use Unsloth.
