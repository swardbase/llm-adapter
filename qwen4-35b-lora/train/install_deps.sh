#!/usr/bin/env bash
# Install the pinned training stack inside the disposable PyTorch container.
# The base image provides torch; unsloth resolves its own compatible
# transformers / trl / unsloth_zoo, and the exact resolved set is written to
# $ARTIFACTS_DIR/env.txt so every run records what it actually used.
#
# Floors we require (docs/sources/unsloth-qwen4-train.md): transformers>=5.26
# for qwen4_moe support, unsloth>=2026.12.9 for offload_layers="auto" and the
# experts-only QLoRA path.
set -euo pipefail

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

UNSLOTH_VERSION="${UNSLOTH_VERSION:-2026.12.10}"
TIKTOKEN_VERSION="${TIKTOKEN_VERSION:-0.9.0}"

log "phase=pip-install unsloth==$UNSLOTH_VERSION tiktoken==$TIKTOKEN_VERSION"
python -m pip install --break-system-packages --upgrade \
  "unsloth==${UNSLOTH_VERSION}" \
  "tiktoken==${TIKTOKEN_VERSION}"

python - <<'PY'
import importlib.metadata as md

required = ["torch", "transformers", "trl", "datasets", "unsloth", "unsloth_zoo",
            "accelerate", "peft", "bitsandbytes", "tiktoken"]
lines = []
for name in required:
    try:
        lines.append(f"{name}=={md.version(name)}")
    except md.PackageNotFoundError:
        lines.append(f"{name}=missing")
text = "\n".join(lines) + "\n"
print(text, end="")

tf = md.version("transformers")
major, minor = (int(part) for part in tf.split(".")[:2])
assert (major, minor) >= (5, 26), f"transformers {tf} is too old for qwen4_moe (need >=5.26)"

import torch

print(f"torch {torch.__version__} cuda {torch.version.cuda}\n")
assert torch.cuda.is_available(), "CUDA is not visible in the container"
print(f"gpu {torch.cuda.get_device_name(0)}\n")
PY

out="${ARTIFACTS_DIR:-.}/env.txt"
mkdir -p "$(dirname "$out")"
python - <<'PY' >"$out"
import importlib.metadata as md

for name in ["torch", "transformers", "trl", "datasets", "unsloth", "unsloth_zoo",
             "accelerate", "peft", "bitsandbytes", "tiktoken"]:
    try:
        print(f"{name}=={md.version(name)}")
    except md.PackageNotFoundError:
        print(f"{name}=missing")
PY
log "resolved environment recorded in $out"
