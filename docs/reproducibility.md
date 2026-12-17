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

One path: `scripts/fetch_assets.sh` reads the pins out of `assets.lock.json` and
drives `scripts/lib/hf_gguf.sh` - the downloader this organization already runs,
vendored verbatim from `ai/llm-server` (commit `eac5be1276d1c5c1f77616e079d80e25c7b5348a`)
and not edited here. It runs `huggingface_hub.snapshot_download` inside
`docker.io/unsloth/unsloth:core-nightly-2026.11.08`, so the transfer speaks Xet and
resumes through the client's `.incomplete` files without installing anything on the
host.

```sh
scripts/fetch_assets.sh --list                    # what the lock pins
scripts/fetch_assets.sh --asset tokenizer_files   # 4.7 MiB: enough for the encoding gate
scripts/fetch_assets.sh --asset base_model_bnb4bit --plan   # budget, no connection to the hub
scripts/fetch_assets.sh --verify                  # re-hash everything in the cache
ASSET_CACHE=/path scripts/fetch_assets.sh
```

What the wrapper adds to the hub client is small and deliberate: the plan line and
the `[hb] done/target GiB (%) at MB/s, ETA` beat come from the vendored file,
together with the refusal to start when free space is below 1.2x the need and the
one-downloader-per-repository guard (two writers of `.incomplete` corrupt each
other). The wrapper contributes two things only: a volume gate, and the acceptance
test.

**Volume gate.** A transfer above `MAX_AUTO_FETCH_GIB` (default 1) is refused unless
`FETCH_CONFIRM` equals `DOWNLOAD-42GB`, the phrase an operator types into the
dispatch. It lives in the tool rather than in a workflow so that a wrong invocation -
a missing `--asset`, a typo in the cache path - cannot move tens of gigabytes nobody
approved.

**Acceptance test.** After the transfer every pinned file is hashed with `sha256sum`
and compared with the lock. The hub verifies its own chunks; this verifies the pin,
which is the contract published with this repository. A file whose size matches a pin
is skipped as present - the same rule the vendored downloader uses - and correctness
is decided by that hash pass, not by a marker file.

Cache root: `$ASSET_CACHE`, else `$GPU_CACHE_DIR/assets`, else
`~/.cache/llm-adapter/assets`. Each asset writes `.asset-applied.<id>.json` inside its
revision directory, and the trainer refuses to load from disk without its own marker,
so a tokenizer-only cache can never pass for a complete base model.

Reuse of identical bytes across revisions comes from the vendored downloader's
hardlink path, which keys off `lfs.sha256` from the hub's own metadata. Its shard
pattern matches `*-00001-of-00033.gguf`, so for `model-0000X-of-00033.safetensors`
it is inert: an identical shard across two revisions is downloaded again rather than
linked. That is accepted deliberately, because editing vendored code to gain it is
the more expensive choice.

Measured throughput belongs to the host, not to the script. One accepted 1.798 GiB
shard, against the window of the job that fetched it, puts a single stream on the GPU
host at roughly 10-12 MB/s, so the full 42.27 GiB is about an hour - which is why the
fetch step budgets seven. A 1.15 MiB/s figure seen from a container on that LAN is a
different network path and must not be used to size the transfer.

`ASSET_LOCK=<file>` points the script at a different lock, which is how the logic is
tested without touching the pinned one.

## Mirrors of the same build

Two repositories publish this build, and they are not peers. `danielhanchen/...` is
where the bytes originate; `unsloth/...` is a machine duplicate of it, and its own
history says so:

```text
unsloth/...        2026-12-17T12:17  Duplicate from danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit
danielhanchen/...  2026-12-17T11:28  Model card: repository renamed; current names, ...
```

Checked on 2026-12-17 through the hub API rather than inferred from the account
name: both repos are public and ungated, both trees list the same 56 paths, and the
files agree by sha256 except `README.md` (4125 B in the origin, 18251 B in the
mirror, which carries the generated Unsloth card). `README-tokenizer.md`, which the
[encoding gate](encoding-gate.md) cites, is byte-identical in both.

The lock follows the **org copy**: an artifact that a paper depends on should be
pinned to the account that will still own it, not to a personal one. The pin is
`unsloth/...@ab5757d473d6`, and moving to it cost one hash entry - `README.md`,
whose org text is 18 251 B against the origin card's 4 125 B - because every other
pinned path is byte-identical in both.

The origin card is still cited, and deliberately so: it carries the only published
memory numbers for this build on this class of hardware (`offload_layers = "auto"`,
Unsloth 2026.12.9: 11.65 GB peak VRAM and 21.3 of 31.3 GB host RAM on 2x T4). Those
are upstream's measurements, quoted with that source, and never as ours.

`README-tokenizer.md`, which the [encoding gate](encoding-gate.md) relies on, is
byte-identical in both repositories, so the switch does not touch the tokenizer
contract. A revision change does cost a transfer: bytes cached under the old revision
are not linked into the new one, so the first fetch under a new pin pays for whatever
it already has - currently one 1.798 GiB shard, about three minutes.

## Re-pinning the base model

1. Read the new revision and its per-file hashes:

   ```sh
   REPO=unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit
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
