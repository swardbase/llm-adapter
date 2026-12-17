# The encoding gate

The single riskiest step in moving this pipeline from Qwen3.8-27B to
Qwen4-35B-A3B is the tokenizer. This document records why, and how the
repository detects a mismatch before spending GPU hours.

## The problem

The 27B pipeline pre-rendered each training row into one text string with a
frozen Jinja chat template and asserted **byte equality** between the stored
string and `tokenizer.apply_chat_template(...)`. That worked because the model's
tokenization is a plain BPE with that template.

Qwen4 is different. Its tokenizer is a **tiktoken-based Chat Encoding**
(`tokenization_qwen4.py` + `encoding_qwen4.py` + `tiktoken.model`, loaded with
`trust_remote_code=True`), with ChatML-style control tokens and `<think>`
handled as ordinary text. The model repo also ships `tokenizer-compat/` — a Jinja
template and a BPE vocabulary — but upstream states it exists **for backward
compatibility only**, and rendering through it does not reproduce Qwen4 token ids.

So "the bytes are equal" is no longer a meaningful parity check. What matters is:
**does the token stream produced locally during training match what the serving
endpoint counts for the same messages?** If not, the adapter is trained on a
sequence the server never feeds it.

## How this repository checks it

`train/train_qwen4.py` never uses a Jinja template. It builds chat messages
(system prompt, user request, assistant `shell` tool call) and encodes them with
the tokenizer itself:

1. **Prefix stability.** `apply_chat_template(messages[:-1], add_generation_prompt=True)`
   must be a strict prefix of `apply_chat_template(messages)`. If it is not, the
   assistant target cannot be masked correctly and the script aborts.
2. **Endpoint parity.** `TRAIN_EXPECTED_PROMPT_TOKENS` is compared against the
   prompt length measured locally. The expected value comes from the serving
   endpoint's own `usage.prompt_tokens` for the same frozen system prompt and
   `shell` tool schema.
3. **Length budget.** Every row must fit `max_seq_length`; right truncation would
   silently cut the assistant target.

Mode `check` runs all of this without loading the model, so it runs on a laptop.

## Reference measurements

Unadapted model, frozen contract, `mode: shell`, from the baseline runs of
2026-12-17 (`qwen4-35b-lora/model-eval/config.base-local.yaml`, 342 requests):

| Measurement                                                 | Value                |
| ----------------------------------------------------------- | -------------------- |
| `usage.prompt_tokens`, min / max                            | 5584 / 5603          |
| mean prompt tokens                                          | 5595                 |
| frozen system prompt (chars)                                | see manifest         |
| requests where the model answered with a valid `shell` call | 78.9 % EN, 86.0 % RU |

So a correct local encoding of the contract prompt is **~5.6k tokens before the
user request**. `TRAIN_MAX_SEQ_LENGTH` must therefore stay well above that: the
27B runs used 8192, and the probe stages 2048 / 4096 / 8192 to show where the
memory cost appears rather than assume it.

## If the gate fails

Usual causes, in the order they should be checked:

1. the tokenizer loaded is not the pinned one (`TRAIN_MODEL`, the asset cache
   revision in the run manifest);
2. the system prompt in `train/data/contracts/opencode/` drifted from what the
   server sends — the server appends its own date/session block, so compare the
   same bytes, not just the head;
3. the tool schema is sent differently (ordering, `additionalProperties`), which
   changes the token count;
4. the endpoint counts differently than the local tokenizer (a real
   train/serve mismatch — stop and fix the serving template before training).

Related: [reproducibility.md](reproducibility.md),
`qwen4-35b-lora/train/data/contracts/opencode/README.md`.
