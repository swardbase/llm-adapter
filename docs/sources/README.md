# Pinned External Sources

Upstream pages are edited without notice. This directory snapshots the external
sources that the Qwen4-35B-A3B LoRA training runtime claims are based on, so the
VRAM figures, quantization layout, `offload_layers` behaviour and recipe steps
are pinned to the text that was actually read on a given date rather than to a
URL that may point somewhere else tomorrow.

[`docs/sources.json`](../sources.json) is the lock file. Each entry records the
`id`, `url`, `role`, saved `file`, `sha256`, `bytes` and short `notes`. Entries
with `"file": null` are reference-only: the page was not snapshotted, only its
HTTP status at retrieval time was recorded.

Saved snapshots are normalized with `prettier` (table padding, list markers,
CRLF to LF), so compare rendered content against upstream rather than raw bytes.
The recorded `sha256` is that of the file as stored in this repository.

## Snapshots

Retrieved on 2026-12-17 (UTC).

| Id                    | File                     | Role                           | Source                                                               |
| --------------------- | ------------------------ | ------------------------------ | -------------------------------------------------------------------- |
| `dh-model-card`       | `dh-model-card.md`       | Quantized model card           | `danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit` (README.md)           |
| `dh-tokenizer-card`   | `dh-tokenizer-card.md`   | Tokenizer card                 | `danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit` (README-tokenizer.md) |
| `unsloth-qwen4-train` | `unsloth-qwen4-train.md` | Fine-tuning guide              | `unsloth.ai/docs/models/qwen4/train`                                 |
| `unsloth-mirror`      | —                        | Mirror (reference only)        | `huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit`              |
| `qwen-upstream`       | —                        | Upstream BF16 (reference only) | `huggingface.co/Qwen/Qwen4-35B-A3B`                                  |

The `unsloth/` repository mirrors the model files of the `danielhanchen/` build:
all 56 model and tokenizer files match by name, size and LFS SHA-256, while its
README is a different document (Unsloth banner plus the upstream Qwen card). The
`danielhanchen/` card therefore remains the pinned text for the quantization and
T4/offload numbers.

## Verify the lock

From the repository root:

```sh
jq -r '.sources[] | select(.file != null) | "\(.sha256)  \(.file)"' docs/sources.json |
  sha256sum -c -
```

## Refresh

Re-fetch a snapshot, format it, then update its `sha256`, `bytes` and
`retrieved_at` in `docs/sources.json`:

```sh
cd docs/sources
curl -fsSL \
  "https://huggingface.co/danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit/raw/main/README.md" \
  -o dh-model-card.md
curl -fsSL \
  "https://huggingface.co/danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit/raw/main/README-tokenizer.md" \
  -o dh-tokenizer-card.md
# Unsloth docs serve markdown when .md is appended to the page URL.
curl -fsSL "https://unsloth.ai/docs/models/qwen4/train.md" -o unsloth-qwen4-train.md
prettier --write --prose-wrap preserve --embedded-language-formatting off *.md
sha256sum *.md
```

Reference-only entries:

```sh
curl -sS -o /dev/null -I -w '%{http_code}\n' \
  "https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit"
curl -sS -o /dev/null -I -w '%{http_code}\n' "https://huggingface.co/Qwen/Qwen4-35B-A3B"
```

If `danielhanchen/…` disappears, the `unsloth/` mirror of the same repo id serves
the same files; record the substitution in the entry's `notes`.
