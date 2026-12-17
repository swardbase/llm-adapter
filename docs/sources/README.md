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
| `unsloth-mirror`      | `unsloth-card.md`        | **Pinned** model card          | `huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit` (README.md)  |
| `qwen-upstream`       | —                        | Upstream BF16 (reference only) | `huggingface.co/Qwen/Qwen4-35B-A3B`                                  |

`danielhanchen/...` is where these bytes originated; `unsloth/...` is the org copy
the hub itself records as `Duplicate from danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit`.
Of the 55 paths in `assets.lock.json`, 54 are identical in both (by LFS oid, or by
content sha256 for the small non-LFS files) and `README.md` differs by design: the
org card is 18 251 B, the origin card 4 125 B.

The lock follows the **org copy**, for durable ownership of a published artifact.
The two cards therefore do different jobs: `unsloth-card.md` is the text that ships
with the pinned bytes, and `dh-model-card.md` stays cited because it is the only one
carrying the published T4 offload and peak-VRAM figures.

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
REV=$(jq -r '.assets[] | select(.id=="base_model_bnb4bit") | .revision' ../assets.lock.json)
curl -fsSL \
  "https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit/raw/$REV/README.md" \
  -o unsloth-card.md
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
