# The encoding gate

The riskiest step in moving this pipeline from Qwen3.8-27B to Qwen4-35B-A3B is
the tokenizer. This document records why, how the repository detects a mismatch,
and the measurements the gate is checked against.

## The problem

The 27B pipeline pre-rendered each training row into one text string with a
frozen Jinja chat template and asserted byte equality between the stored string
and `tokenizer.apply_chat_template(...)`. That worked because that model's
tokenization is a plain BPE driven by that template.

Qwen4 is not. Its tokenizer is a tiktoken-based **Chat Encoding**
(`tokenization_qwen4.py` + `encoding_qwen4.py` + `tiktoken.model`, loaded with
`trust_remote_code=True`): protocol delimiters are control tokens, and only they
may be encoded as special, so user text cannot inject them. The model repo also
ships `tokenizer-compat/` (a Jinja template and a BPE vocabulary), but upstream
states it exists for backward compatibility only, and rendering through it does
not reproduce Qwen4 token ids.

So "the bytes are equal" is no longer a meaningful parity check. What matters
is: **does the token stream produced locally during training match what the
serving endpoint counts for the same messages?** If not, the adapter is trained
on a sequence the server never feeds it.

## How this repository checks it

`train/train_qwen4.py` never uses a Jinja template. It builds chat messages
(system prompt, user request, assistant `shell` tool call) and encodes them with
the tokenizer itself:

1. **Prefix stability.** `apply_chat_template(messages[:-1], add_generation_prompt=True)`
   must be a strict prefix of `apply_chat_template(messages)`. Otherwise the
   assistant target cannot be masked and the script aborts.
2. **Endpoint parity.** `TRAIN_EXPECTED_PROMPT_TOKENS` is either `N` (compared
   with `TRAIN_TOKEN_TOLERANCE`, default 8) or a `MIN-MAX` range reported by the
   serving endpoint for this contract. The range form is the honest one: prompt
   length varies with the user request.
3. **Length budget.** Every row must fit `max_seq_length`; right truncation
   would silently cut the assistant target.

`--mode check` runs all three without loading the model: 564 rows in ~4 s.
`--mode probe` and `--mode train` load that same tokenizer explicitly after the
model. The tokenizer `FastLanguageModel.from_pretrained` returns is never used
for rows: it renders through `tokenizer-compat/`, which rejects the contract's
string tool arguments, so encoding through it fails instead of training on the
wrong ids.

## Tokenizer/serving parity

`train/tokenizer_parity.py` is the exact version of check 2. It encodes every
frozen evaluation task with the pinned tokenizer and compares against the
`served_prompt_tokens` the endpoint reported for the same task, recorded in
`train/tokenizer-parity.json`.

```sh
# record from a baseline run (needs the run directory, no endpoint at verify time)
TRAIN_TOKENIZER_DIR=<cache>/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit/<revision> \
python train/tokenizer_parity.py --mode record \
  --run glab-eval/results/<run-en> --run glab-eval/results/<run-ru> \
  --tasks glab-eval/tasks.jsonl --tasks glab-eval/tasks.ru.jsonl

# verify, as CI does
TRAIN_TOKENIZER_DIR=... python train/tokenizer_parity.py --mode verify
```

Measured 2026-12-17 against the local serving endpoint, unadapted model, frozen
`shell` contract, `mode=shell` (suite `base-local`, see `model-eval/`):

| Suite | Tasks | Exact matches | Max abs delta | Prompt tokens (min / mean / max) |
| ----- | ----: | ------------: | ------------: | -------------------------------- |
| en    |    38 |            38 |             0 | 5584 / 5590.7 / 5603             |
| ru    |    38 |            38 |             0 | 5587 / 5592.6 / 5605             |
| both  |    76 |            76 |             0 | 5584 / 5591.6 / 5605             |

The local tokenizer reproduces the serving tokenization **exactly** for all 76
task prompts. Two consequences: the frozen contract bytes really are what the
server sends, and 5.6k tokens of prompt must be budgeted before the assistant
turn — `TRAIN_MAX_SEQ_LENGTH=8192` leaves room, 2048 does not.

The reference file is data, not a log: 76 task ids and integers, with the
contract hashes so a silent contract change fails the gate too. A negative
control (perturbing one recorded count by +1) makes `--mode verify` exit 1.

## Dependencies this tokenizer needs

Discovered while running the gate, and pinned in `train/install_deps.sh`:

| Package    | Why                                                             |
| ---------- | --------------------------------------------------------------- |
| `tiktoken` | the Chat Encoding reads its ranks from `tiktoken.model`         |
| `blobfile` | tiktoken reads any vocabulary path through blobfile             |
| `xgrammar` | imported by the tokenizer for constrained decoding; needs torch |

xgrammar is only used inside `init_xgrammar()`, but transformers' dynamic-module
loader resolves every name in the remote code and refuses to import the tokenizer
without it. The CPU gate therefore registers a placeholder
(`train_qwen4.ensure_tokenizer_importable`) that raises if anything calls it,
which keeps a torch-free CI job possible. GPU runs install the real package.

## If the gate fails

Causes, in the order to check:

1. the tokenizer loaded is not the pinned one (`TRAIN_TOKENIZER_DIR`, the
   revision in the run manifest);
2. the contract bytes drifted from what the server sends — the server appends
   its own date/session block, so compare the same bytes, not just the head;
3. the tool schema is serialized differently (key order, `additionalProperties`),
   which changes the token count;
4. the endpoint counts differently than the local tokenizer: a real train/serve
   mismatch. Stop and fix the serving template before training.

Related: [reproducibility.md](reproducibility.md),
[ci-runner.md](ci-runner.md),
`qwen4-35b-lora/train/data/contracts/opencode/README.md`.
