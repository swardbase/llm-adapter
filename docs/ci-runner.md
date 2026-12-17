# CI runner guide

This repository runs three GitHub Actions workflows:

| Workflow                        | Where it runs                                                 | Purpose                                            |
| ------------------------------- | ------------------------------------------------------------- | -------------------------------------------------- |
| `.github/workflows/pr.yml`      | GitHub-hosted `ubuntu-latest`                                 | CPU-only checks: formatting, lint, validators      |
| `.github/workflows/gpu.yml`     | Self-hosted runner, labels `self-hosted, linux, gpu, rtx5090` | Probe / train / eval on the home GPU               |
| `.github/workflows/release.yml` | GitHub-hosted `ubuntu-latest`                                 | Assemble and publish a GitHub Release on `v*` tags |

GPU stages need real hardware: one RTX 5090D v2 (24 GiB VRAM, 96 GiB host RAM)
reachable only as a self-hosted runner. This page documents the one-time host
setup and the rules the workflows rely on.

## Where each gate runs

The CPU gates and the GPU work run on different forges, because that is where
the hardware and the runtime live:

| Work                                     | Runner                        | Workflow                                    |
| ---------------------------------------- | ----------------------------- | ------------------------------------------- |
| Formatting, shell, datasets, secret scan | GitHub-hosted `ubuntu-latest` | `.github/workflows/pr.yml`                  |
| Encoding gate (tokenizer vs serving)     | GitHub-hosted `ubuntu-latest` | `.github/workflows/pr.yml` (`encoding` job) |
| Memory probe                             | Forgejo Actions runner `gpu`  | `.forgejo/workflows/probe-qwen4.yaml`       |
| Training, adapter evaluation (later)     | same `gpu` runner             | `.forgejo/workflows/` (added per stage)     |

`github` cannot reach the card: the GPU host is a LAN machine whose runner label
is `gpu`, rootless Podman, no sudo, POSIX `sh` for `run` steps (every step here
therefore invokes `bash -euo pipefail <<'BASH'`). `.github/workflows/gpu.yml` is
the GitHub-runner variant of the same pipeline and stays unused until a
self-hosted runner with the labels `[self-hosted, linux, gpu, rtx5090]` is
registered against the GitHub repository. Dispatching it without one simply
never starts.

### Python version

The tokenizer stack needs a CPython with wheels: `tiktoken` ships cp39-cp313 and
its source build caps at PyO3/3.13, so the encoding job pins
`actions/setup-python@v5` with `3.12` rather than inheriting the runner default
(ubuntu-latest moved to 3.14, where the gate dies building a wheel). The training
container brings its own interpreter; `train/install_deps.sh` prints the resolved
set into `env.txt` either way, so a version that only exists in one place is
visible in the artifact.

### Reading GPU-run output

This Forgejo (15.0.11) exposes `GET /repos/{o}/{r}/actions/runs` but **not** the
jobs or logs endpoints (`/actions/runs/{id}/jobs`, `/actions/runs/{id}/logs`
return 404), and `tea actions runs logs` fails for the same reason. The
convention, taken from `ai/llm-server`, is that the workflow publishes its own
output: every run force-pushes `ci/probe-report` containing

| File                           | Content                                                               |
| ------------------------------ | --------------------------------------------------------------------- |
| `ci-probe/ci-action.log`       | the whole run log, failures included                                  |
| `ci-probe/status.json`         | GPU memory, RAM, disk, which pinned assets are cached                 |
| `ci-probe/probe-summary.jsonl` | one line per probed sequence length: status, peak VRAM, peak RSS      |
| `ci-probe/latest-run.txt`      | the host path of the newest run directory (full artifacts live there) |

So read the run with:

```sh
git fetch forge ci/probe-report
git show forge/ci/probe-report:ci-probe/ci-action.log
git show forge/ci/probe-report:ci-probe/status.json | jq .
```

### The gpu runner

Facts recorded from the runner (they drive every path below):

- Host `ai-host`, RTX 5090 (24 GiB, compute capability 12.0), 96 GiB RAM, one
  NVMe; `1.6 TiB` free on `/srv/containers`.
- Jobs run as the `runner` user; `/srv/containers/runner` is writable and is
  where every cache and artifact lives. `/srv/models` is root-owned - do not use
  it.
- One GPU, one job: `/srv/containers/runner/gpu.lock` is shared with `ai/llm-server`,
  which serves the active model. A probe or a training run must hold the lock and
  must not start while a model occupies VRAM.
- Training image `docker.io/pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime` is
  used with `--pull=never`; pre-pull it, the runner has no registry credentials.

### Probe

```sh
# read-only: GPU state, asset cache, previous runs
curl -fsS -X POST -H "Authorization: token $FORGEJO_TOKEN" \
  -H 'Content-Type: application/json' \
  "$FORGEJO_URL/api/v1/repos/<owner>/<repo>/actions/workflows/probe-qwen4.yaml/dispatches" \
  -d '{"ref":"main","inputs":{"action":"status"}}'
```

`action=fetch` downloads the pinned base model (42.27 GiB) into
`/srv/containers/runner/assets` (verified, idempotent, needs no GPU and no lock).
It needs podman and `docker.io/unsloth/unsloth:core-nightly-2026.11.08`, because the
download runs inside that image (its venv carries `huggingface_hub`, so the transfer
speaks Xet). The lock decides what is acceptable, the step prints a plan line and a
`[hb]` heartbeat with a rate and an ETA, and `FETCH_CONFIRM` from the dispatch input
has to satisfy the volume gate inside `scripts/fetch_assets.sh` before a byte moves.
`action=probe` refuses to start while more than 1 GiB of VRAM is in use unless
`preempt=true`: measuring peak VRAM next to a served model produces a number
that means nothing, and stopping that model may cut off the endpoint answering
the very terminal you dispatch from. So the intended sequence is: `status`,
`fetch`, then stop the served model deliberately, then `probe` with
`preempt=true`.

Per-stage results land in `/srv/containers/runner/training/llm-adapter/runs/<probe-stamp>/`
(`run_manifest_probe_<length>.json`, `probe_summary.txt`, `probe.log`,
`nvidia-smi-samples.csv`) and a trimmed copy is force-pushed to the report branch
`ci/probe-report`, so the numbers are reviewable without shell access.

`action=train` runs the full adapter training with the same card discipline
(`confirm_train=TAKE-GPU`, `preempt=true`, exclusive `gpu.lock`): `train_qwen4.py
--mode train` for `train_steps` optimizer steps (default 141 = one epoch of the
564-row shell mix) at `max_seq_length` (default 8192; the probe must have proved
that length fits, and the trainer refuses any run whose rows exceed it). Results
land in `runs/<train-stamp>/` (`run_manifest_train.json` with the `memory` and
`train` blocks, `adapter/` whose per-file hashes the manifest records, `train.log`,
`nvidia-smi-samples.csv`); the trimmed copy goes to the report branch like the
probe's. Adapter weights stay on the host - publishing them is a separate
decision.

## GPU exclusivity

- Every GPU job takes an exclusive `flock` on `/srv/containers/runner/gpu.lock`
  for its whole duration (assets fetch, GPU stages, artifact upload). The lock
  is held by a small holder process that spans workflow steps and is released
  by an `if: always()` step.
- **Concurrent GPU dispatches must fail fast, not queue.** `flock -n` never
  waits: a second dispatch exits immediately with
  `gpu.lock is held by another GPU job` and you re-dispatch later. This is
  intended behaviour, not a bug, and it protects against two jobs overlapping
  when several runner instances share the host or someone uses the GPU
  interactively.
- If a hard crash ever orphans a holder, recover with `pgrep -af
gpu-lock-holder` and `kill` the pid; the lock also self-expires as a safety
  net.

## Host prerequisites

Install and verify on the GPU host (as the user that will run the runner):

| Tool                                | Why                                                         |
| ----------------------------------- | ----------------------------------------------------------- |
| NVIDIA driver + `nvidia-smi`        | GPU visibility; the workflow refuses to run without it      |
| `podman`                            | Launches all GPU containers (`--device nvidia.com/gpu=all`) |
| `nvidia-container-toolkit`          | Exposes the GPU to podman via CDI                           |
| `uv`                                | Python project runner for the eval harness                  |
| `shellcheck`                        | Local pre-push mirror of the `pr.yml` shell lint            |
| `prettier`                          | Local pre-push mirror of the `pr.yml` Markdown check        |
| `flock` (util-linux), `git`, `curl` | Locking and runner operation                                |

Expose the GPU to podman through CDI once:

```sh
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
```

Pre-pull the runtime images (the workflows use `podman --pull=never` so jobs
fail fast instead of downloading at dispatch time):

```sh
podman pull docker.io/pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime
# plus the serving image pinned by the eval suite under
# qwen4-35b-lora/lora-eval/, if different.
```

Prepare the shared artifact tree:

```sh
sudo mkdir -p /srv/containers/runner/training /srv/containers/runner/assets
sudo chown -R "$USER":"$USER" /srv/containers/runner
: > /srv/containers/runner/gpu.lock   # the flock file itself, stays empty
```

Layout under `/srv/containers/runner/`:

- `gpu.lock` — the exclusive GPU lock (see above).
- `assets/` — `GPU_CACHE_DIR`: pinned model assets downloaded by
  `scripts/fetch_assets.sh` from `assets.lock.json`, sha256-verified. Persist
  it; refetching base weights is the slow part of a cold run.
- `training/<adapter_id>/runs/<adapter_id>-<stage>-<UTC timestamp>/` — one run
  directory per stage execution; uploaded as a workflow artifact
  (probe: memory measurements, train: manifest + adapter + `SHA256SUMS`,
  eval: reports + `aggregate.json`).
- `training/<adapter_id>/{hf,pip-cache,triton,torchinductor}/` — container
  caches mounted into probe/train jobs.

## One-time runner registration

Use the official [actions runner](https://github.com/actions/runner/releases)
installed directly on the GPU host (not inside a container, so `nvidia-smi`
and podman are visible to the job). Check the Releases page for the newest
`v2.x` tag and substitute it below:

```sh
mkdir -p ~/actions-runner && cd ~/actions-runner
curl -L -o actions-runner.tar.gz \
  "https://github.com/actions/runner/releases/download/v2.325.0/actions-runner-linux-x64-v2.325.0.tar.gz"
tar xzf actions-runner.tar.gz
```

Get a registration token from the repository: **Settings → Actions → Runners →
New runner → self-hosted** (the token is shown once and expires within an
hour). Register with the labels `gpu.yml` selects on:

```sh
./config.sh \
  --url https://github.com/swardbase/llm-adapter \
  --token '<REGISTRATION_TOKEN>' \
  --name gpu-rtx5090 \
  --labels self-hosted,linux,gpu,rtx5090 \
  --unattended
```

Run the runner as a systemd service so it survives reboots. `svc.sh` runs the
service as the installing user, which keeps GPU and rootless-podman access:

```sh
sudo ./svc.sh install
sudo ./svc.sh start
sudo ./svc.sh status
```

With rootless podman, enable lingering so the service can reach the user
podman socket without an active login session: `loginctl enable-linger
"$USER"`. Logs are in `~/actions-runner/_diag/`. To unregister later:
`./config.sh remove --token '<REGISTRATION_TOKEN>'` followed by
`sudo ./svc.sh uninstall`.

## Environment expectations

- `GPU_CACHE_DIR=/srv/containers/runner/assets` — set by `gpu.yml`'s job
  environment and passed to `scripts/fetch_assets.sh`. It is a fixed host
  path on purpose (cache survives between jobs); do not point it at an
  ephemeral temp directory.
- `HF_TOKEN` — a **repository secret** (Settings → Secrets and variables →
  Actions → Repository secrets). `gpu.yml` reads `secrets.HF_TOKEN` and passes
  it into GPU containers as an environment variable only. It is never echoed
  into logs, never written to a file in the repository, and never duplicated
  into the runner's `.env`.
- Any other host-side credentials (e.g. container registry auth for
  `podman pull`) belong to the host's own credential stores, such as
  `${XDG_CONFIG_HOME}/containers/auth.json`.

The rule: secrets live in repository secrets and, where genuinely host-local,
in the runner host's credential stores — never in repository files, never in
workflow YAML, never in job logs.

## Contracts the workflows call

`gpu.yml` and `pr.yml` fail loudly if any of these are missing:

| Path                                                                      | Runs on       | Contract                                                                                                                                                                                                                                                |
| ------------------------------------------------------------------------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scripts/fetch_assets.sh` + `scripts/lib/hf_gguf.sh` + `assets.lock.json` | host          | Downloads each pinned asset into `$GPU_CACHE_DIR` inside the download image, verifies sha256 from the lock file, exits non-zero on mismatch                                                                                                             |
| `tools/scan_secrets.py`                                                   | host          | Stdlib only; `--root .` scans the tree, exit code 1 on findings                                                                                                                                                                                         |
| `qwen4-35b-lora/train/run_probe.sh`                                       | GPU container | Reads `TRAIN_MAX_SEQ_LENGTH`, writes memory measurements into `$ARTIFACTS_DIR`                                                                                                                                                                          |
| `qwen4-35b-lora/train/run_train_qwen4.sh`                                 | GPU container | Writes `manifest.json`, `adapter/` (config + safetensors) into `$ARTIFACTS_DIR`                                                                                                                                                                         |
| `qwen4-35b-lora/lora-eval/run_lora_eval.sh`                               | host          | Starts/stops its own GPU serving containers, drives `glab-eval` `run_eval.py --mode shell` + `score.py` for `EVAL_REPS` repetitions, writes reports and `aggregate.json` into `$ARTIFACTS_DIR`; assumes the gpu.lock is already held by the calling job |

## Verifying the setup

```sh
nvidia-smi
podman run --rm --device nvidia.com/gpu=all docker.io/library/ubuntu nvidia-smi
uv --version && shellcheck --version && npx --yes prettier@3 --version
```

Then dispatch `gpu.yml` with `stage=probe` from the Actions tab and check the
uploaded `*-probe-*` artifact, and dispatch it twice in quick parallel to
confirm the second run fails fast on the lock.

Related: [`pr.yml`](../.github/workflows/pr.yml),
[`gpu.yml`](../.github/workflows/gpu.yml),
[`release.yml`](../.github/workflows/release.yml).
