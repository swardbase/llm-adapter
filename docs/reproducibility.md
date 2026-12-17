# Reproducibility

Two rules: **nothing is fetched implicitly**, and **every number names the build
that produced it**.

## What is pinned

| Input                                | Pinned as                                                            | Where recorded                         |
| ------------------------------------ | -------------------------------------------------------------------- | -------------------------------------- |
| Base model weights + config          | repo id, **git revision**, per-file sha256 and byte size             | `assets.lock.json`                     |
| Tokenizer files (CPU gate)           | same revision, 8 files, 4.9 MB, same per-file sha256                 | `assets.lock.json` (`tokenizer_files`) |
| Documentation snapshots              | url, retrieval timestamp, sha256 of the stored copy                  | `docs/sources.json`                    |
| Python environment                   | resolved versions printed by `train/install_deps.sh`                 | `env.txt` inside each run artifact     |
| Task suite + harness                 | `config_hash` over config, tasks, harness scripts and docs snapshots | every run `manifest.json`              |
| Frozen contract bytes (prompt, tool) | sha256                                                               | dataset manifests and run manifests    |
| Dataset                              | per-file `source_sha256`, row counts, tool-schema hash               | `train/data/**/dataset_manifest.json`  |

The base-model repo is updated upstream, so the **git revision** is the pin —
never the branch name. `assets.lock.json` carries it:

```sh
scripts/fetch_assets.sh --list
```

## Fetching

```sh
scripts/fetch_assets.sh                  # all assets, verified, idempotent
scripts/fetch_assets.sh --asset base_model_bnb4bit
scripts/fetch_assets.sh --verify         # re-hash everything in the cache
scripts/fetch_assets.sh --asset tokenizer_files   # 4.9 MB: enough for the encoding gate
ASSET_CACHE=/path scripts/fetch_assets.sh
```

Cache root: `$ASSET_CACHE`, else `$GPU_CACHE_DIR/assets`, else
`~/.cache/llm-adapter/assets`. Behaviour: files download to `.part`, are
accepted only after sha256 and size match the lock, and a cached file with a
matching marker is skipped without being re-read — so the 45.4 GB base is
downloaded once and reused by probe, training and evaluation. The script
refuses any repo that is not in the lock.

The bytes themselves are stored once. `$CACHE/_by-sha256/xx/<sha256>` is the
canonical copy and each asset directory holds a hardlink to it, so the same
weights reached through two mirrors or two revisions occupy the disk once and cost
no network the second time; a log line reads `store hit <path> (N bytes, no
network)`. Hardlinks need one filesystem, which the store is on by construction,
and a cross-device failure falls back to a copy rather than to a download. This
exists because the cache was originally keyed by `repo/revision` alone, which made
choosing between two byte-identical mirrors cost a 42 GiB re-download.

Transfers resume. A file downloads to `<target>.part`; if that partial already
exists it is continued with `curl -C -`, and a partial longer than the pinned size
is restarted because it cannot be a prefix. Partials are deleted only when sha256
rejects them, so an interrupted job costs a re-run, not a re-download - which is
what makes a step timeout recoverable rather than fatal. `--speed-limit 10240
--speed-time 60` aborts a stalled stream instead of letting it hold a job for
hours, and `--jobs N` downloads N files at once (the base asset is 33 shards of
about 1.8 GiB). `HF_ENDPOINT` points at a mirror; `FETCH_STORE=0` disables the
content-addressed store.

Throughput is a property of the host's uplink, not of this script, and it has not
been measured on ai-host: measured from a container on that LAN, one stream pulled
about 1.15 MiB/s, which would put 42 GiB near 10 hours and is why the fetch is
parallel, resumable, and bounded by recoverable timeouts.

`ASSET_LOCK=<file>` points the script at a different lock, which is how the cache
logic is tested without touching the pinned one.

Both assets share one cache directory. Each writes `.asset-applied.<id>.json`
inside its revision directory, and the whole-lock marker `lock.applied.json` is
written only when **every** asset in the lock is complete, so a tokenizer-only
fetch can never be mistaken for a full base model. The trainer insists on its own
asset marker before it loads from disk.

`TRAIN_LOCAL_ASSETS=1` makes the trainer refuse to reach the network, so a long
run cannot start against a half-populated cache.

## Mirrors of the same build

`unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit` (revision `ab5757d473d6c4ee62dcbc32548598455d557ecc`)
is a mirror of the pinned `danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit`
(revision `4d22cdf7ca216cda27207cf992d049ab926030f2`), published about 49 minutes
later. Verified on 2026-12-17: 55 files and 42.27 GiB on both sides; all 33 weight
shards, `config.json`, `tiktoken.model` and `tokenizer-compat/*` share the same
LFS oid, which is the sha256; all 28 non-LFS files were downloaded from both and
hashed, and every one matches except `README.md` (4125 B against 18251 B).
`README-tokenizer.md`, which documents the chat encoding protocol this repository
depends on, is identical in both.

So the pin is a citation choice, not a technical one: the origin build is pinned
because its model card is the text quoted in `docs/sources/`, and moving to the
mirror later costs only the lock change plus a fresh card snapshot — the store
means no bytes are re-downloaded.

## Re-pinning the base model

1. Read the new revision and its per-file hashes:

   ```sh
   REPO=danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit
   REV=$(curl -fsS "https://huggingface.co/api/models/$REPO" | jq -r .sha)
   curl -fsS "https://huggingface.co/api/models/$REPO/tree/main?recursive=true" \
     | jq -r --arg r "$REV" '.[] | select(.type=="file")
        | [.path, (.lfs.size // .size), (.lfs.oid // "REPLACE_WITH_SHA256")] | @tsv'
   ```

   LFS files already carry the sha256 in `lfs.oid`; the ~20 small non-LFS files
   must be downloaded and hashed (`sha256sum`) — that is only about 11 MB.

2. Update `assets.lock.json` (revision, sizes, hashes, `retrieved_at`).
3. `scripts/fetch_assets.sh --verify`.
4. Re-run `TRAIN_MODE=check python qwen4-35b-lora/train/train_qwen4.py`; the
   encoding gate must still agree with the serving endpoint.
5. Commit the lock change on its own, with the reason in the message. A pin
   change invalidates previously reported adapter numbers.

## What a run must write

Every GPU run writes, into its `$ARTIFACTS_DIR`:

- `env.txt` — resolved Python packages;
- `run_manifest_<mode>.json` — base model repo + revision, dataset dirs and row
  count, contract hashes, LoRA config, `max_seq_length`, steps, timings,
  `peak_vram_bytes`, `peak_host_rss_kb`, adapter file hashes;
- `nvidia-smi-samples.csv` — sampled by the workflow from the host while the
  container runs, so memory readings belong to that job.

A number that cannot be tied to one of these manifests is not reportable.

## Caching, and where the time goes

The host keeps `HF_HOME`, `PIP_CACHE_DIR`, `TRITON_CACHE_DIR` and
`TORCHINDUCTOR_CACHE_DIR` on the fast volume and mounts them into the training
container, so the only per-run network cost is `pip install` of the pinned stack.
CI caches the same keys for the CPU gates (`uv` store, prettier, shellcheck).

## The tokenizer, specifically

Qwen4's tokenizer is a tiktoken-based Chat Encoding; the Jinja under
`tokenizer-compat/` in the model repo exists for backward compatibility and does
**not** reproduce Qwen4 token ids. So the repository does not pre-render training
rows through a Jinja template. `train/train_qwen4.py` builds chat messages and
lets the tokenizer encode them, then checks the prompt token count against what
the serving endpoint reported for the same bytes (`TRAIN_EXPECTED_PROMPT_TOKENS`

- `docs/encoding-gate.md`). If those disagree, training and serving disagree too
  — the gate stops the run instead.
