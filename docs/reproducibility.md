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

Both assets share one cache directory. Each writes `.asset-applied.<id>.json`
inside its revision directory, and the whole-lock marker `lock.applied.json` is
written only when **every** asset in the lock is complete, so a tokenizer-only
fetch can never be mistaken for a full base model. The trainer insists on its own
asset marker before it loads from disk.

`TRAIN_LOCAL_ASSETS=1` makes the trainer refuse to reach the network, so a long
run cannot start against a half-populated cache.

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
