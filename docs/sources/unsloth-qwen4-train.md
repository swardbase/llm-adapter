> For the complete documentation index, see [llms.txt](https://unsloth.ai/docs/llms.txt). Markdown versions of documentation pages are available by appending `.md` to page URLs; this page is available as [Markdown](https://unsloth.ai/docs/models/qwen4/train.md). Agents can also search and read this documentation through its [MCP server](https://unsloth.ai/docs/~gitbook/mcp).

# Qwen4 Fine-tuning Guide

Fine-tune Qwen4-35B-A3B with Unsloth on 8GB VRAM or for free on Colab and Kaggle.

You can now fine-tune **Qwen4 35B-A3B** with [Unsloth](https://github.com/unslothai/unsloth)! Qwen4 has a 35B MoE (3B active) backbone and a 20B parameter n-gram table (engram). You can fine-tune Qwen4 35B-A3B locally on just 8GB VRAM with Unsloth.

- **NEW!** [Fine-tune Qwen4 GGUFs](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/gguf-training.md) from `UD-IQ1_S` to `UD-Q4_K_XL`. Train a **LoRA adapter** directly on a [Qwen4 GGUF](https://unsloth.ai/docs/models/qwen3.5/gguf-benchmarks.md) locally or free on Colab or Kaggle.
- Unsloth trains Qwen4 **3x faster** with **80% less VRAM** and **no accuracy loss** vs. other optimized setups.
- You can also train in FFT, BF16, FP8, NF4 (4-bit QLoRA) or use the [pre-quantized bnb-4bit checkpoint](#all-notebooks). The bnb-4bit notebooks run on a Colab T4 High-RAM or Kaggle T4 × 2.
- `UD-Q4_K_XL` fits on **8GB VRAM + 32GB RAM** with attention LoRA and Auto offload.
- `offload_layers = "auto"` keeps layers on the GPU, then uses system RAM and SSD as needed.
- We made [Qwen4 GGUF training](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/gguf-training.md) **1.4x faster** on 22GB GPUs by moving layers back into spare VRAM.
- Start with **attention LoRA** and keep the vision layers, routed experts and engram frozen.
- Run your LoRA directly on the original GGUF in [Unsloth Desktop](https://unsloth.ai/docs/desktop.md) without merging.

<a href="#quickstart" class="button primary" data-icon="bolt">Quickstart</a><a href="#all-notebooks" class="button secondary" data-icon="book">All notebooks</a><a href="https://unsloth.ai/docs/models/qwen4/train.md#choose-a-format" class="button secondary" data-icon="magnifying-glass-chart">Analysis</a>

{% columns %}
{% column width="50%" %}
[**Free Colab T4** · UD-IQ2\_XXS](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen4_%2835B_A3B%29-GGUF_Conversational_IQ2_XXS.ipynb)

{% embed url="<https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen4_(35B_A3B)-GGUF_Conversational_IQ2_XXS.ipynb>" %}
{% endcolumn %}

{% column width="50%" %}
[**Kaggle T4 × 2** · UD-Q4\_K\_XL](https://www.kaggle.com/notebooks/welcome?src=https://github.com/unslothai/notebooks/blob/main/nb/Kaggle-Qwen4_%2835B_A3B%29-GGUF_Conversational_Q4_K_XL.ipynb&accelerator=nvidiaTeslaT4)

{% embed url="<https://www.kaggle.com/notebooks/welcome?src=https://github.com/unslothai/notebooks/blob/main/nb/Kaggle-Qwen4_(35B_A3B)-GGUF_Conversational_Q4_K_XL.ipynb&accelerator=nvidiaTeslaT4>" %}
{% endcolumn %}
{% endcolumns %}

### ⚡ Quickstart <a href="#quickstart" id="quickstart"></a>

{% tabs %}
{% tab title="Unsloth Desktop" %}
{% stepper %}
{% step %}

#### Install Unsloth <a href="#unsloth-guide" id="unsloth-guide"></a>

You can fine-tune Qwen4 locally on Windows and Linux with Unsloth Desktop.

<a href="https://unsloth.ai/download" class="button primary" data-icon="down-to-bracket">Download Unsloth</a>
{% endstep %}

{% step %}

#### Train Qwen4

Go to **Train → On device** and select your Qwen4 **GGUF**. Upload your [dataset](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/datasets-guide.md) or pick one from Hugging Face.

Select **LoRA** and set **Offload layers** to **Auto**. We recommend starting with **1,024 tokens**, batch size **1** and gradient accumulation **4**.

Click **Start Training**. The first step can take an extra 1–4 minutes to compile the kernels. You can check GPU and RAM usage in **More → Monitor**.
{% endstep %}

{% step %}

#### Export and chat

Unsloth automatically saves a **Q8\_0 LoRA GGUF** in your run folder. Load your run in **Chat** and click **Compare Mode** to try your fine-tune alongside the original Qwen4.
{% endstep %}
{% endstepper %}
{% endtab %}

{% tab title="Python" %}

#### SFT recipe

Update [Unsloth](https://unsloth.ai/docs/get-started/install.md) first. Training GGUFs requires Transformers 5.18 or newer.

{% code collapsedlinecount="10" %}

```bash
python -m pip install -U unsloth unsloth_zoo "transformers>=5.18" "gguf>=0.17.0" tiktoken
```

{% endcode %}

Save one conversation per line in `messages.jsonl`. For example, to fine-tune Qwen4 to route support tickets, include examples for both `billing` and `shipping`.

{% code collapsedlinecount="10" %}

```jsonl
{"messages":[{"role":"user","content":"Route to billing or shipping. I was charged twice."},{"role":"assistant","content":"billing"}]}
{"messages":[{"role":"user","content":"Route to billing or shipping. Where’s my order?"},{"role":"assistant","content":"shipping"}]}
```

{% endcode %}

We’ll fine-tune `UD-Q4_K_XL` for 30 steps. For a free Colab T4, change `quant` to `"UD-IQ2_XXS"`. You only need to specify the first GGUF shard. Unsloth downloads both!

{% code expandable="true" collapsedlinecount="10" %}

```python
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

dataset = load_dataset("json", data_files = "messages.jsonl", split = "train")
max_seq_length = 1024
quant = "UD-Q4_K_XL"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name     = "unsloth/Qwen4-35B-A3B-GGUF",
    gguf_file      = f"{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf",
    gguf_packed    = True,
    offload_layers = "auto",
    max_seq_length = max_seq_length,
)

def encode(row):
    tokens = tokenizer.apply_chat_template(
        row["messages"], tokenize = True, add_generation_prompt = False,
        return_dict = True, return_tensors = "pt",
    )
    return {"input_ids": tokens["input_ids"][0].tolist()}

dataset = dataset.map(encode, remove_columns = dataset.column_names)
dataset = dataset.filter(lambda row: 0 < len(row["input_ids"]) <= max_seq_length)
if not len(dataset):
    raise ValueError("No complete conversations fit. Check max_seq_length.")

model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "in_proj_qkv", "in_proj_z", "out_proj",
    ],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)
model.print_trainable_parameters()

trainer = SFTTrainer(
    model = model,
    processing_class = tokenizer,
    train_dataset = dataset,
    args = SFTConfig(
        max_length = max_seq_length,
        packing = False,
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = 30,
        learning_rate = 2e-4,
        optim = "adamw_8bit",
        weight_decay = 0.001,
        logging_steps = 1,
        seed = 3407,
        output_dir = "outputs/qwen4",
        report_to = "none",
    ),
)
trainer.train()
model.save_pretrained("qwen4_lora")
tokenizer.save_pretrained("qwen4_lora")
```

{% endcode %}

This trains attention and Gated DeltaNet (GDN) LoRAs and skips conversations over 1,024 tokens. Our [notebooks](#all-notebooks) also show how to train on assistant responses only.

Try an unseen ticket like “Route to billing or shipping. My parcel never arrived.” Check if your fine-tune replies with just `shipping`.

#### Save and export

For [llama.cpp](https://unsloth.ai/docs/models/qwen4.md#run-qwen4-in-llama-cpp), save just the LoRA adapter and use it with the same GGUF you trained on.

{% code collapsedlinecount="10" %}

```python
model.save_pretrained_gguf(
    "qwen4_lora_gguf", tokenizer,
    save_method = "lora", quantization_method = "q8_0",
)
```

{% endcode %}

{% code collapsedlinecount="10" %}

```bash
llama-cli -m /path/to/first-shard.gguf --lora /path/to/adapter.gguf
```

{% endcode %}

You can also [merge directly to GGUF](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/gguf-training.md#saving-and-exporting) using the source quant, even with split GGUFs and offloaded layers, without writing a 16-bit copy.
{% endtab %}
{% endtabs %}

### Qwen4 training benchmarks <a href="#choose-a-format" id="choose-a-format"></a>

We trained Qwen4 for **40 steps** on an RTX PRO 6000 96GB with 1,024 tokens and rank 16 LoRA **including the MoE experts**. `UD-Q4_K_XL` used **44GB** vs **84GB** for BF16!

| Format                  | Peak VRAM | Mean loss gap vs BF16 |
| ----------------------- | --------- | --------------------- |
| BF16                    | 84GB      | Reference             |
| FP8                     | 57GB      | 0.005                 |
| GGUF `UD-Q4_K_XL`       | 44GB      | 0.009                 |
| NF4 (experts only)      | 42GB      | 0.011                 |
| NF4 (all linear layers) | 41GB      | 0.028                 |
| GGUF `UD-IQ2_XXS`       | 33GB      | 0.044                 |

The loss gap is the mean absolute difference in training loss per step. Two BF16 runs differed by **0.005**. See our [full GGUF benchmarks](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/gguf-training.md#loss-against-bf16-fp8-and-nf4).

{% hint style="success" %}
**How does Qwen4 fit on a free T4?** We freeze the experts and use `offload_layers = "auto"` to stream layers from RAM, then SSD. `UD-IQ1_S` peaked at **12.4GB VRAM** and ran at **14.5s/step** on a free Colab T4.
{% endhint %}

### Pre-quantized bnb-4bit accuracy <a href="#bnb-4bit-accuracy" id="bnb-4bit-accuracy"></a>

The [bnb-4bit notebooks](#all-notebooks) use the [FP8-engram build](https://huggingface.co/danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit). Only the routed experts use NF4. The engram is stored in FP8, and the rest stays BF16. FP8 is only the storage format here, so the build also runs on a T4.

We measured next-token KLD against the BF16 model on WikiText-2 (64 × 1,024 tokens):

| Build                                                                                                    | Size         | PPL    | Mean KLD  | 99th pct KLD | Top-1 agreement |
| -------------------------------------------------------------------------------------------------------- | ------------ | ------ | --------- | ------------ | --------------- |
| BF16 source                                                                                              | 113.7GB      | 8.5368 | Reference | Reference    | Reference       |
| bnb-4bit, FP8 engram (`unsloth-bnb-4bit`)                                                                | **45.4GB**   | 8.5710 | 0.0777    | 0.849        | 89.04%          |
| bnb-4bit, BF16 engram (`unsloth-bnb-4bit-bf16ngram`)                                                     | 65.9GB       | 8.5764 | 0.0777    | 0.875        | 88.95%          |
| `load_in_4bit = True` on the BF16 model (also quantizes attention, Gated DeltaNet and the shared expert) | Not measured | 8.7840 | 0.1467    | 1.432        | 84.33%          |

The FP8-engram build is 20.5GB smaller, with similar accuracy in this test. Both pre-quantized builds roughly halve mean KLD versus quantizing every linear layer on the fly. With float16 compute, PPL was 8.582 with the FP8 engram and 8.584 with the BF16 engram.

### NaN gradient norms on T4 (float16) <a href="#nan-on-t4" id="nan-on-t4"></a>

With `dtype = None`, Unsloth uses **float16** on GPUs without bfloat16 support, such as T4 and V100. This issue does not affect bfloat16 training.

Float16 training multiplies the loss by a **loss scale** so small gradients don't round to zero. The scale starts at **65536**. That can be too high for the first few Qwen4 batches. A gradient can overflow the float16 limit (65504), producing NaN LoRA gradients. When this happens the trainer:

- logs `grad_norm` as `nan`
- skips that step's update
- halves the scale and tries again

Skipped steps also don't advance the learning rate schedule, so warmup starts later. The loss itself stays finite.

We traced the first overflow to the gated RMSNorm in the first Gated DeltaNet layer. A few rows with near-zero activations make its input gradient very large. In the run below, the scaler backed off to 2048, after which the remaining steps were finite.

**To reduce skipped steps,** start the loss scale lower with one environment variable, set before importing Unsloth:

{% code collapsedlinecount="10" %}

```python
import os
os.environ["UNSLOTH_FP16_INIT_SCALE"] = "8192" # only used for float16 training
from unsloth import FastLanguageModel
```

{% endcode %}

- The default is unchanged. Without the variable, the scale still starts at 65536.
- It has no effect on bfloat16 GPUs, DeepSpeed or FSDP, or if you set your own `GradScaler` settings.
- When resuming from a checkpoint, the saved scale is kept.
- Needs Unsloth **2026.12.9** or newer (`pip install -U unsloth unsloth_zoo`).

On an RTX 5090, we trained `UD-Q4_K_XL` for 30 steps with the same seed and data in BF16, in FP16 with the default scale, and in FP16 with `UNSLOTH_FP16_INIT_SCALE=8192`:

<figure><img src="https://3215535692-files.gitbook.io/~/files/v0/b/gitbook-x-prod.appspot.com/o/spaces%2FxhOjnexMCB3dmuQFQ2Zq%2Fuploads%2F4Uwlvex68EsH0RqeRxvZ%2Fqwen4-fp16-loss-scale-t4-nan.png?alt=media" alt="Training loss and loss scale across 30 Qwen4 LoRA steps"><figcaption><p>Qwen4-35B-A3B UD-Q4_K_XL LoRA. Crosses mark skipped steps (NaN grad norm).</p></figcaption></figure>

| Run (30 steps)                       | Skipped steps    | Average loss | Mean loss gap vs BF16 |
| ------------------------------------ | ---------------- | ------------ | --------------------- |
| BF16                                 | none             | 0.657        | Reference             |
| FP16, default scale 65536            | 1, 2, 3, 4 and 8 | 0.678        | 0.021                 |
| FP16, `UNSLOTH_FP16_INIT_SCALE=8192` | 1 and 2          | 0.665        | 0.008                 |

Starting at 8192 reduced skipped steps from **5 to 2** and brought the average training loss closer to BF16 in this run.

On two smaller models that did not overflow, lowering the starting scale barely changed final training loss. We trained Qwen3-4B and Llama-3.2-3B QLoRA on a T4 in FP16 for 60 steps with starts from 65536 down to 1024. There were no skipped steps, and the final loss was within **0.0001** of each other. Both runs were within **0.003** of an FP32 reference.

We don't recommend going much lower. At 1024, about **50% more** of the smallest LoRA gradients round to zero, compared with about **7% more** at 8192.

{% hint style="info" %}
Qwen4 can still skip early steps at 8192. If your GPU supports bfloat16, use it instead. It skipped no steps in this comparison.
{% endhint %}

**If float16 still skips steps,** try the float32 backward pass for gated RMSNorm. It rescales the result into float16 range to avoid overflow.

{% code collapsedlinecount="10" %}

```python
import os
os.environ["UNSLOTH_GATED_NORM_FP16"] = "1" # float16 training only
from unsloth import FastLanguageModel
```

{% endcode %}

On a Kaggle T4 with Qwen3.5-0.8B and the default loss scale, skipped steps fell from **8 to 0** and 30-step training loss from **1.092 to 1.050**. Step time increased about 2%, so it is off by default. The opt-in needs `unsloth_zoo` from [GitHub main](https://github.com/unslothai/unsloth-zoo).

### 🦥 Fine-tuning tips

- **QLoRA** with `load_in_4bit = True` now [quantizes only the routed experts](https://github.com/unslothai/unsloth/pull/22701) when there’s enough VRAM. Unsloth automatically uses faster INT8 LoRA kernels on RTX 3090, 4090, 5090 and L4.
- **Training the experts?** Add `target_parameters = ["gate_up_proj", "down_proj"]` to `get_peft_model` and keep `lora_dropout = 0`. If rank 16 won’t fit, Auto can [lower the expert rank](https://github.com/unslothai/unsloth/pull/22920) to 8 or 4 with `UNSLOTH_OFFLOAD_EXPERT_LORA_LOWER_RANK=1` set before loading.
- **Out of VRAM?** Keep batch size 1, reduce `max_seq_length` or try a smaller GGUF. If training is slow, check how many layers are on SSD. More system RAM helps!
- **`grad_norm` is `nan` on a T4?** Try `UNSLOTH_FP16_INIT_SCALE=8192` before importing Unsloth. See [NaN gradient norms on T4](#nan-on-t4).
- For [GRPO](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/tutorial-train-your-own-reasoning-model-with-grpo.md), Unsloth now [encodes each Qwen4 prompt once](https://github.com/unslothai/unsloth/releases/tag/v0.1.931-beta) and shares it across completions.

### All notebooks

Click your GPU below and select **Run all**. On Kaggle, enable **Internet** and select **GPU T4 x2** for `UD-Q3_K_XL`, `UD-Q4_K_XL` and bnb-4bit.

| Qwen4-35B-A3B     | Colab                                                                                                                                          | Kaggle                                                                                                                                                                                            |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GGUF `UD-IQ1_S`   | [Free T4](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen4_%2835B_A3B%29-GGUF_Conversational_IQ1_S.ipynb)       | [T4](https://www.kaggle.com/notebooks/welcome?src=https://github.com/unslothai/notebooks/blob/main/nb/Kaggle-Qwen4_%2835B_A3B%29-GGUF_Conversational_IQ1_S.ipynb&accelerator=nvidiaTeslaT4)       |
| GGUF `UD-IQ2_XXS` | [Free T4](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen4_%2835B_A3B%29-GGUF_Conversational_IQ2_XXS.ipynb)     | [T4](https://www.kaggle.com/notebooks/welcome?src=https://github.com/unslothai/notebooks/blob/main/nb/Kaggle-Qwen4_%2835B_A3B%29-GGUF_Conversational_IQ2_XXS.ipynb&accelerator=nvidiaTeslaT4)     |
| GGUF `UD-Q2_K_XL` | [T4 High-RAM](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen4_%2835B_A3B%29-GGUF_Conversational_Q2_K_XL.ipynb) | [T4](https://www.kaggle.com/notebooks/welcome?src=https://github.com/unslothai/notebooks/blob/main/nb/Kaggle-Qwen4_%2835B_A3B%29-GGUF_Conversational_Q2_K_XL.ipynb&accelerator=nvidiaTeslaT4)     |
| GGUF `UD-Q3_K_XL` | [T4 High-RAM](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen4_%2835B_A3B%29-GGUF_Conversational_Q3_K_XL.ipynb) | [T4 × 2](https://www.kaggle.com/notebooks/welcome?src=https://github.com/unslothai/notebooks/blob/main/nb/Kaggle-Qwen4_%2835B_A3B%29-GGUF_Conversational_Q3_K_XL.ipynb&accelerator=nvidiaTeslaT4) |
| GGUF `UD-Q4_K_XL` | [T4 High-RAM](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen4_%2835B_A3B%29-GGUF_Conversational_Q4_K_XL.ipynb) | [T4 × 2](https://www.kaggle.com/notebooks/welcome?src=https://github.com/unslothai/notebooks/blob/main/nb/Kaggle-Qwen4_%2835B_A3B%29-GGUF_Conversational_Q4_K_XL.ipynb&accelerator=nvidiaTeslaT4) |
| BF16              | [G4](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen4_%2835B_A3B%29-Conversational_BF16.ipynb)                  | —                                                                                                                                                                                                 |
| FP8               | [L4](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen4_%2835B_A3B%29-Conversational_FP8.ipynb)                   | —                                                                                                                                                                                                 |
| NF4               | [L4](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen4_%2835B_A3B%29-Conversational_NF4.ipynb)                   | —                                                                                                                                                                                                 |
| bnb-4bit          | [T4 High-RAM](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen4_%2835B_A3B%29-Conversational_bnb_4bit.ipynb)     | [T4 × 2](https://www.kaggle.com/notebooks/welcome?src=https://github.com/unslothai/notebooks/blob/main/nb/Kaggle-Qwen4_%2835B_A3B%29-Conversational_bnb_4bit.ipynb&accelerator=nvidiaTeslaT4)     |

---

# Agent Instructions

This documentation is published with GitBook. GitBook is the documentation platform designed so that both humans and AI agents can read, navigate, and reason over technical content effectively. Learn more at gitbook.com.

## Querying This Documentation

If you need additional information that is not directly available in this page, you can query the documentation by asking a question.

Perform an HTTP GET request on the following URL with the `ask` and `goal` query parameters:

```
GET https://unsloth.ai/docs/models/qwen4/train.md?ask=<question>&goal=<user_goal>
```

`ask` is the immediate question: it should be specific, self-contained, and written in natural language.
`goal` is what the user is ultimately trying to achieve, the reason they need the answer. Sharing it helps GitBook give you a better, more relevant answer. A goal is most helpful when it describes the outcome the user wants rather than restating the question. For example, with `ask=how do I create an API token`, a goal like `automate deployments from our CI pipeline` lets GitBook tailor the answer to that use case.

The response will contain a direct answer to the question and relevant excerpts and sources from the documentation.

Use this mechanism when the answer is not explicitly present in the current page, you need clarification or additional context, or you want to retrieve related documentation sections.
