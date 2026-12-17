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

Two transports, one contract. Both accept a file only after its sha256 and size
match `assets.lock.json`, and the lock - not the hub - is the authority: the hub
verifies its own chunks, the lock is the pin published with this repository.

```sh
# Preferred on a host with podman: the hub client inside an image that already
# carries huggingface_hub, so it speaks Xet and nothing is installed on the host
scripts/fetch_hub.sh --asset base_model_bnb4bit
scripts/fetch_hub.sh --asset tokenizer_files --verify   # re-hash, no network

# Where there is no container runtime: plain HTTPS with curl
scripts/fetch_assets.sh                  # all assets, verified, idempotent
scripts/fetch_assets.sh --asset base_model_bnb4bit --jobs 4
scripts/fetch_assets.sh --verify         # re-hash everything in the cache
ASSET_CACHE=/path scripts/fetch_assets.sh
```

`fetch_hub.sh` exists because these weights are served over Xet (`resolve`
redirects to a `cdn.hf.co/xet-bridge-*` URL carrying an `x-xet-hash`), which curl
cannot speak at all. It runs `snapshot_download` in
`docker.io/unsloth/unsloth:core-nightly-2026.11.08` (`/opt/unsloth-venv/bin/python3`),
restricts the transfer to the exact pinned paths through `allow_patterns`, and
refuses to start a second fetch for the same repository, because two writers of
`.incomplete` files corrupt each other.

Both scripts print the same two kinds of line, so one format reads the same across
repositories: a plan before any transfer, then a heartbeat every 30 s.

```text
plan: 55 files, 40.21 GiB to download, 2.1 GiB present, 920 GiB free
[hb] 1.80/42.27 GiB (4.3%) at 11.3 MB/s, ETA 58m12s
[hb] 1.80/42.27 GiB (4.3%) at 0.0 MB/s, ETA 58m12s, stalled 30s
```

The plan refuses to start when free space is below 1.2x what the transfer needs.
The heartbeat sums landed and in-flight bytes, because the client moves a finished
file out of its `.cache` directory: watching either side alone is not monotonic,
and a beat built from it would report a stall that is not happening. A window that
moved nothing is named `stalled`, and its ETA falls back to the average rate
instead of reading like a stopped transfer.

Cache root: `$ASSET_CACHE`, else `$GPU_CACHE_DIR/assets`, else
`~/.cache/llm-adapter/assets`. A cached file with a matching marker is skipped
without being re-read, so the 42.27 GiB base is downloaded once and reused by
probe, training and evaluation. Both scripts refuse any repo that is not in the
lock.

The bytes themselves are stored once. `$CACHE/_by-sha256/xx/<sha256>` is the
canonical copy and each asset directory holds a hardlink to it, so the same
weights reached through two mirrors or two revisions occupy the disk once and cost
no network the second time; a log line reads `store hit <path> (N bytes, no
network)`. Hardlinks need one filesystem, which the store is on by construction,
and a cross-device failure falls back to a copy rather than to a download. This
exists because the cache was originally keyed by `repo/revision` alone, which made
choosing between two byte-identical mirrors cost a 42 GiB re-download.

A store object is shared, so its name is the only claim on its content, and the
hash is recomputed from the object before it is handed out. An object whose bytes
disagree with its name is removed and re-fetched, and the line reads
`store object corrupted`. The same sharing sets a rule for anyone working in the
cache by hand: **never edit a cached file in place**, because a write through a
hardlink changes the shared object as well. Remove the file and re-run the fetch.

Transfers resume. `fetch_assets.sh` writes `<target>.part` and continues it with
`curl -C -`; a partial longer than the pinned size is restarted because it cannot
be a prefix. Partials are deleted only when sha256 rejects them, so an interrupted
job costs a re-run rather than a re-download, which is what makes a step timeout
recoverable instead of fatal. `--speed-limit 10240 --speed-time 60` aborts a
stalled stream instead of letting it hold a job for hours, and `--jobs N`
downloads N files at once. `HF_ENDPOINT` points at a mirror; `FETCH_STORE=0`
disables the content-addressed store.

Measured throughput belongs to the host, not to the script. One accepted 1.798 GiB
shard, against the window of the job that fetched it, puts a single curl stream on
the GPU host at roughly 10-12 MB/s, so the full 42.27 GiB is about an hour - which
is why the fetch step budgets seven. A 1.15 MiB/s figure seen from a container on
that LAN is a different network path and must not be used to size the transfer.

`ASSET_LOCK=<file>` points a script at a different lock, which is how the cache
logic is tested without touching the pinned one.

Both assets share one cache directory. Each writes `.asset-applied.<id>.json`
inside its revision directory, and the whole-lock marker `lock.applied.json` is
written only when **every** asset in the lock is complete, so a tokenizer-only
fetch can never be mistaken for a full base model. The trainer insists on its own
asset marker before it loads from disk.

`TRAIN_LOCAL_ASSETS=1` makes the trainer refuse to reach the network, so a long
run cannot start against a half-populated cache.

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
contract. Because the cache is content-addressed, a revision change transfers only
what is genuinely absent: bytes already in `_by-sha256` are re-linked under the new
revision directory. Bytes that were fetched before the store existed are not there,
which is why the first fetch under the new pin pays for the 1.8 GiB shard that an
earlier run left outside the store.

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
