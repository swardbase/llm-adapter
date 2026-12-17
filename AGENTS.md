# Agent guide

This repository holds LoRA adapters that make one model reliable at one
production tool contract. It is written to be operated by an agent.

## First move

1. Read the adapter's README — `qwen4-35b-lora/README.md` — for the base model
   pin, the dataset, the encoding decision and the current eval numbers.
2. Read [docs/reproducibility.md](docs/reproducibility.md) — nothing may be
   fetched or installed that is not pinned.
3. Start with a step that needs no GPU:

   ```sh
   cd qwen4-35b-lora/glab-eval && uv run python validate_tasks.py
   scripts/fetch_assets.sh --asset tokenizer_files
   DEPS_PROFILE=cpu bash qwen4-35b-lora/train/install_deps.sh
   TRAIN_TOKENIZER_DIR=<cache-dir> python qwen4-35b-lora/train/tokenizer_parity.py
   TRAIN_MODE=check python qwen4-35b-lora/train/train_qwen4.py
   python3 tools/scan_secrets.py --root . --exclude '*/.venv/*' --exclude '*/__pycache__/*' \
     --exclude '*/results/*/responses.jsonl' --exclude '*/results/*/failures.jsonl' \
     --exclude '*/glab-eval/docs/help-repo-view.txt'
   ```

   The encoding commands are the ones that catch a real bug: if
   `tokenizer_parity.py` fails, the token ids the adapter would train on are not
   the ids the server produces, and every number downstream is meaningless.
   `TRAIN_TOKENIZER_DIR` is the revision directory `fetch_assets.sh` prints.

## Rules that are not negotiable

- **Never edit generated data by hand.** Regenerate it: see
  `qwen4-35b-lora/train/data/README.md`. Generated files carry a manifest of
  source hashes; a hand edit breaks the manifest and the gate.
- **Do not add network fetches to training or evaluation code.** If a new
  external input appears, pin it in `assets.lock.json` first.
- **Probe before training.** `train/run_probe.sh` measures the memory budget. A
  45.4 GB model on a 24 GiB GPU only works with host-RAM offload, and the
  sequence-length regime is the part nobody has published numbers for.
- **The harness is frozen.** `glab-eval/` tasks, docs snapshots, chat template
  and scoring change only deliberately, with a new `config_hash` and a fresh
  baseline. Do not "fix" a score by editing a task.
- **Quote a number with its suite and build.** An adapter number and a control
  number are comparable only if they share the harness hash and the served
  build. State both, or state neither.

## GPU access from inside a container

A common failure: the agent runs in a container with no `nvidia-smi` and no GPU
devices, while the host has one. Do not install drivers and do not fall back to
CPU training. Ask the operator to relaunch the container with:

- NVIDIA CDI device (podman): `--device nvidia.com/gpu=all`
- Rootless podman socket, so GPU containers can be started from here:
  `-v /run/user/$(id -u)/podman/podman.sock:/run/podman/podman.sock`
  `-e CONTAINER_HOST=unix:///run/podman/podman.sock`
- `HF_TOKEN` if the weights are gated

Verify with `nvidia-smi` and `podman info`.

If the GPU host is already busy with training, an adapter-free control run can
go to a locally served copy of the same model instead — see
`qwen4-35b-lora/model-eval/`.

## Public-tree hygiene

This repository is public.

- Session-derived material (agent transcripts, captured prompts, production
  probes) is **never** added. It contains real project names, real hostnames and
  third-party addresses. Publish aggregates produced by a scrub script, or do
  not publish.
- `tools/scan_secrets.py` is a hard gate. The identifier pack it uses
  (`tools/names.pack`) is intentionally untracked — keep it out of the tree.
- No credentials in committed files, ever. Endpoints: only loopback or
  container-local aliases (`127.0.0.1`, `host.containers.internal`) naming the
  served build, because a run manifest must attribute its numbers to a build.
  A routable hostname, a host filesystem path or a key is a finding — stop and
  regenerate the manifest rather than scrubbing the commit.
