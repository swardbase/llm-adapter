#!/usr/bin/env bash
# Install the pinned Python stack inside a disposable container or venv.
#
# Profiles:
#   gpu (default) the training stack: unsloth pulls its own compatible
#                 transformers / trl / unsloth_zoo, so only the two pins we must
#                 control explicitly are given here.
#   cpu           the tokenizer stack only, for the encoding gate (no torch, no
#                 unsloth, ~5 min less image work in CI).
#
# Floors (docs/sources/unsloth-qwen4-train.md): transformers>=5.26 for qwen4_moe
# support, unsloth>=2026.12.9 for offload_layers="auto" and the experts-only
# QLoRA path. The exact resolved set is written to $ARTIFACTS_DIR/env.txt so
# every run records what it actually used.
#
# Why blobfile and xgrammar: the pinned tokenizer is a tiktoken Chat Encoding, so
# tiktoken reads its vocabulary through blobfile. xgrammar is imported by the
# tokenizer's constrained-decoding path; it depends on torch, so it belongs to the
# gpu profile only - the CPU gate registers a placeholder instead
# (train_qwen4.ensure_tokenizer_importable).
set -euo pipefail

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

PROFILE="${DEPS_PROFILE:-gpu}"
UNSLOTH_VERSION="${UNSLOTH_VERSION:-2026.12.10}"
TIKTOKEN_VERSION="${TIKTOKEN_VERSION:-0.9.0}"
BLOBFILE_VERSION="${BLOBFILE_VERSION:-4.0.0}"
XGRAMMAR_VERSION="${XGRAMMAR_VERSION:-0.2.9}"
TRANSFORMERS_VERSION="${TRANSFORMERS_VERSION:-5.27.1}"

PYTHON="${PYTHON:-python}"

case "$PROFILE" in
  gpu)
    log "profile=gpu pip-install unsloth==$UNSLOTH_VERSION tiktoken==$TIKTOKEN_VERSION"
    "$PYTHON" -m pip install --break-system-packages --upgrade \
      "unsloth==${UNSLOTH_VERSION}" \
      "tiktoken==${TIKTOKEN_VERSION}" \
      "blobfile==${BLOBFILE_VERSION}" \
      "xgrammar==${XGRAMMAR_VERSION}"
    ;;
  cpu)
    log "profile=cpu pip-install transformers tiktoken blobfile"
    # The training image's Python is externally managed (PEP 668); the gpu branch
    # already passes this flag and the container is disposable, so cpu matches.
    "$PYTHON" -m pip install --break-system-packages --upgrade \
      "transformers==${TRANSFORMERS_VERSION}" \
      "tiktoken==${TIKTOKEN_VERSION}" \
      "blobfile==${BLOBFILE_VERSION}"
    ;;
  *)
    log "unknown DEPS_PROFILE=$PROFILE (expected gpu or cpu)"
    exit 2
    ;;
esac

"$PYTHON" - <<'PY'
import importlib.metadata as md

required = [
    "transformers", "tiktoken", "blobfile", "xgrammar",
    "trl", "datasets", "unsloth", "unsloth_zoo", "accelerate", "peft",
    "bitsandbytes", "torch",
]
for name in required:
    try:
        print(f"{name}=={md.version(name)}")
    except md.PackageNotFoundError:
        print(f"{name}=missing")

transformers = md.version("transformers")
major, minor = (int(part) for part in transformers.split(".")[:2])
assert (major, minor) >= (5, 26), f"transformers {transformers} is too old for qwen4_moe (need >=5.26)"
PY

if [ "$PROFILE" = gpu ]; then
  "$PYTHON" - <<'PY'
import torch

print(f"torch {torch.__version__} cuda {torch.version.cuda}")
assert torch.cuda.is_available(), "CUDA is not visible in the container"
print(f"gpu {torch.cuda.get_device_name(0)}")
PY
fi

out="${ARTIFACTS_DIR:-.}/env.txt"
mkdir -p "$(dirname "$out")"
"$PYTHON" - <<'PY' >"$out"
import importlib.metadata as md

for name in [
    "transformers", "tiktoken", "blobfile", "xgrammar",
    "trl", "datasets", "unsloth", "unsloth_zoo", "accelerate", "peft",
    "bitsandbytes", "torch",
]:
    try:
        print(f"{name}=={md.version(name)}")
    except md.PackageNotFoundError:
        print(f"{name}=missing")
PY
log "resolved environment recorded in $out"
