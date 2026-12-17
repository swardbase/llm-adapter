#!/usr/bin/env python3
"""QLoRA adapter for Qwen4-35B-A3B under the frozen OpenCode `shell` contract.

The pipeline is deliberately gate-first: nothing touches the GPU until the
datasets, the tool contract and the tokenizer encoding have all been verified,
because the expensive part (a 45.4 GB bnb-4bit MoE with host-RAM offload) is
also the part that is hardest to debug mid-run.

Stages (TRAIN_MODE):
  check  dataset mix + contract hashes + tokenizer encoding + length budget.
         No model load, no GPU. This is what CI and a laptop can run.
  probe  load the model, attach LoRA, run TRAIN_STEPS steps, write memory
         measurements. Use this before committing to a long run.
  train  the real run.

Encoding note. The 27B pipeline pre-rendered each row to a text string with a
frozen Jinja template and asserted byte equality against the stored text.
Qwen4 does not allow that shortcut: its tokenizer is a tiktoken-based Chat
Encoding (`tokenization_qwen4.py` + `encoding_qwen4.py`), and the Jinja under
`tokenizer-compat/` exists for backward compatibility only, so a rendered
string is not the token stream the served model sees. Here each row is turned
into chat messages and encoded by the tokenizer itself, exactly like the
serving endpoint does, and the loss is masked to the assistant turn only.

All inputs are pinned: the base model revision comes from assets.lock.json, and
`fetch_assets.sh` must have populated the cache first (TRAIN_LOCAL_ASSETS=1
makes this script refuse to hit the network).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
import threading
import types
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "glab-eval"
DATA_DIR = ROOT / "train" / "data"
CONTRACT_DIR = DATA_DIR / "contracts" / "opencode"
LOCK_PATH = ROOT.parent / "assets.lock.json"
ASSET_ID = "base_model_bnb4bit"

sys.path.insert(0, str(EVAL_ROOT))

DEFAULT_MODEL = "unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit"
DEFAULT_MIX = "tasks/shell/en,tasks/shell/ru,url/shell/en,url/shell/ru,ext/shell/en,ext/shell/ru"
# Attention-only LoRA: full-attention projections plus the Gated DeltaNet
# projections. Routed experts, the shared expert, the engram, the router and
# the vision stack stay frozen. See docs/sources/unsloth-qwen4-train.md.
ATTENTION_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


MODEL_NAME = os.environ.get("TRAIN_MODEL", DEFAULT_MODEL)
MODE = os.environ.get("TRAIN_MODE", "check")
MIX = os.environ.get("TRAIN_MIX", DEFAULT_MIX)
ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", "/workspace/artifacts/runs/dev"))
MAX_SEQ_LENGTH = int(os.environ.get("TRAIN_MAX_SEQ_LENGTH", "8192"))
MAX_STEPS = int(os.environ.get("TRAIN_STEPS", "200" if MODE == "train" else "1"))
LORA_R = int(os.environ.get("TRAIN_LORA_R", "16"))
LORA_ALPHA = int(os.environ.get("TRAIN_LORA_ALPHA", "16"))
LEARNING_RATE = float(os.environ.get("TRAIN_LR", "2e-4"))
BATCH_SIZE = int(os.environ.get("TRAIN_BATCH_SIZE", "1"))
GRAD_ACCUM = int(os.environ.get("TRAIN_GRAD_ACCUM", "4"))
SEED = int(os.environ.get("TRAIN_SEED", "3407"))
OFFLOAD_LAYERS = os.environ.get("TRAIN_OFFLOAD_LAYERS", "auto")
# Optional expert-stack LoRA. Nothing in this repository has measured its peak
# memory, so it stays off until the probe on this card says the budget allows it.
EXPERT_LORA = env_bool("TRAIN_EXPERT_LORA")
LOCAL_ASSETS = env_bool("TRAIN_LOCAL_ASSETS")
HF_TOKEN = os.environ.get("HF_TOKEN") or None
EXPECTED_PROMPT_TOKENS = os.environ.get("TRAIN_EXPECTED_PROMPT_TOKENS")

_started = time.monotonic()
_stop_heartbeat = threading.Event()
progress: dict[str, Any] = {"phase": "init", "step": 0, "max_steps": MAX_STEPS, "loss": None}


def log(message: str) -> None:
    print(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}] {message}", flush=True)


def heartbeat() -> None:
    while not _stop_heartbeat.wait(30):
        log(
            "heartbeat phase={phase} step={step}/{max_steps} loss={loss} elapsed={:.0f}s".format(
                time.monotonic() - _started, **progress
            )
        )


def pinned_asset() -> dict[str, Any]:
    if not LOCK_PATH.is_file():
        raise RuntimeError(f"missing pin file: {LOCK_PATH}")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    for asset in lock.get("assets", []):
        if asset.get("id") == ASSET_ID:
            return asset
    raise RuntimeError(f"{ASSET_ID} is not pinned in {LOCK_PATH}")


def ensure_tokenizer_importable() -> None:
    """Make the pinned tokenizer importable without installing xgrammar.

    transformers' dynamic-module loader resolves every name mentioned by the
    model repo's remote tokenizer code, and `tokenization_qwen4.py` imports
    `xgrammar` - used only inside `init_xgrammar()` for constrained decoding.
    xgrammar depends on torch, which a CPU-only gate must not pull in. The
    placeholder below satisfies the loader and raises if anything ever calls the
    API, so encoding stays honest about what it needs.
    """
    try:
        if importlib.util.find_spec("xgrammar") is not None:
            return
    except (ImportError, ValueError):  # pragma: no cover - exotic install states
        return

    stub = types.ModuleType("xgrammar")

    class TokenizerInfo:  # noqa: D101 - placeholder for the real API
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise NotImplementedError(
                "xgrammar is not installed; it is needed for constrained decoding, "
                "not for tokenizing"
            )

    stub.TokenizerInfo = TokenizerInfo  # type: ignore[attr-defined]
    sys.modules["xgrammar"] = stub
    log("xgrammar absent: registered a placeholder (tokenization does not use it)")


def resolve_model_path() -> tuple[str, str | None]:
    """Prefer the pinned, sha256-verified local cache over the hub.

    Returns the path/repo and the revision to request. The revision is always
    explicit: the upstream repo is updated, so its branch head is not a
    reproducible source.
    """
    asset = pinned_asset()
    if asset["repo"] != MODEL_NAME and MODEL_NAME != DEFAULT_MODEL:
        raise RuntimeError(
            f"TRAIN_MODEL={MODEL_NAME} is not the pinned asset repo {asset['repo']}"
        )
    cache = Path(
        os.environ.get(
            "ASSET_CACHE",
            Path(os.environ.get("GPU_CACHE_DIR", Path.home() / ".cache/llm-adapter")) / "assets",
        )
    )
    local = cache / asset["repo"] / asset["revision"]
    marker = local / f".asset-applied.{ASSET_ID}.json"
    if local.is_dir() and marker.is_file():
        log(f"model source=local revision={asset['revision'][:12]} path={local}")
        return str(local), None
    if LOCAL_ASSETS:
        raise RuntimeError(
            f"TRAIN_LOCAL_ASSETS=1 but the pinned asset is not cached at {local}; "
            "run scripts/fetch_assets.sh first"
        )
    log(f"model source=hub repo={asset['repo']} revision={asset['revision'][:12]}")
    return asset["repo"], asset["revision"]


def resolve_tokenizer_path() -> tuple[str, str | None]:
    """Tokenizer source: TRAIN_TOKENIZER_DIR for CPU-only checks, else the model.

    The check mode needs a few MB of tokenizer files rather than 45 GB of weights,
    so CI can run it after fetching only the pinned `tokenizer_files` asset.
    """
    local_dir = os.environ.get("TRAIN_TOKENIZER_DIR")
    if local_dir:
        if not (Path(local_dir) / "tokenizer_config.json").is_file():
            raise RuntimeError(f"TRAIN_TOKENIZER_DIR={local_dir} has no tokenizer_config.json")
        return local_dir, None
    return resolve_model_path()


def load_shell_contract() -> tuple[dict[str, Any], str]:
    tool = json.loads((CONTRACT_DIR / "shell-tool.json").read_text(encoding="utf-8"))
    system_prompt = (CONTRACT_DIR / "system-prompt.txt").read_text(encoding="utf-8")
    return tool, system_prompt


def dataset_dirs() -> list[str]:
    dirs = [item.strip() for item in MIX.split(",") if item.strip()]
    if not dirs:
        raise RuntimeError("TRAIN_MIX is empty")
    for name in dirs:
        for part in name.split("/"):
            if part in ("", "..", "/"):
                raise RuntimeError(f"unsafe TRAIN_MIX entry: {name!r}")
        if not (DATA_DIR / name / "sft.jsonl").is_file():
            raise RuntimeError(f"missing dataset: train/data/{name}/sft.jsonl")
    return dirs


def load_rows(dirs: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in dirs:
        count = 0
        with (DATA_DIR / name / "sft.jsonl").open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                row["_dataset"] = name
                row["_line"] = line_number
                rows.append(row)
                count += 1
        manifest_path = DATA_DIR / name / "dataset_manifest.json"
        manifest = {}
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = manifest.get("counts", {}).get("examples")
        if expected is not None and expected != count:
            raise RuntimeError(f"{name}: {count} rows but manifest says {expected}")
        if manifest and manifest.get("shape") not in (None, "shell"):
            raise RuntimeError(f"{name}: manifest shape {manifest.get('shape')!r}, expected shell")
        log(f"dataset dir={name} rows={count} manifest={'ok' if manifest else 'absent'}")
    log(f"dataset total rows={len(rows)} dirs={len(dirs)}")
    return rows


def contract_report(tool: dict[str, Any], system_prompt: str) -> dict[str, Any]:
    report = {
        "system_prompt_sha256": hashlib.sha256(system_prompt.encode()).hexdigest(),
        "tool_sha256": hashlib.sha256(
            json.dumps(tool, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "tool_name": tool["function"]["name"],
    }
    if report["tool_name"] != "shell":
        raise RuntimeError(f"contract tool is {report['tool_name']!r}, expected 'shell'")
    log(
        f"contract tool={report['tool_name']} "
        f"system_sha={report['system_prompt_sha256'][:12]} tool_sha={report['tool_sha256'][:12]}"
    )
    return report


def to_messages(row: dict[str, Any], system_prompt: str) -> list[dict[str, Any]]:
    """Chat messages for one row: frozen system prompt, request, tool call."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": row["prompt"]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_shell",
                    "type": "function",
                    "function": {
                        "name": "shell",
                        "arguments": json.dumps({"command": row["expected_command"]}),
                    },
                }
            ],
        },
    ]


def ids_of(rendered: Any) -> list[int]:
    if isinstance(rendered, dict):
        return list(rendered["input_ids"][0] if hasattr(rendered["input_ids"], "ndim") else rendered["input_ids"])
    if hasattr(rendered, "tolist"):
        return [int(value) for value in rendered.tolist()]
    if rendered and isinstance(rendered[0], list):
        return [int(value) for value in rendered[0]]
    return [int(value) for value in rendered]


def encode_row(tokenizer: Any, messages: list[dict[str, Any]], tool: dict[str, Any]) -> dict[str, list[int]]:
    """Tokenize the conversation and mask the loss to the assistant turn.

    The prefix (everything up to and including the generation prompt) must be a
    strict prefix of the full render; if it is not, the template is not
    prefix-stable and training would learn a token stream the server never
    produces, so we stop instead of silently training on a wrong target.
    """
    prefix = ids_of(
        tokenizer.apply_chat_template(
            messages[:-1], tools=[tool], add_generation_prompt=True, tokenize=True
        )
    )
    full = ids_of(
        tokenizer.apply_chat_template(
            messages, tools=[tool], add_generation_prompt=False, tokenize=True
        )
    )
    if full[: len(prefix)] != prefix:
        at = next((i for i, (a, b) in enumerate(zip(prefix, full)) if a != b), min(len(prefix), len(full)))
        raise RuntimeError(
            f"chat template is not prefix-stable at token {at}: "
            f"prefix_len={len(prefix)} full_len={len(full)}"
        )
    if len(full) <= len(prefix):
        raise RuntimeError("the assistant turn encodes to zero tokens")
    labels = [-100] * len(prefix) + full[len(prefix):]
    return {"input_ids": full, "labels": labels, "prompt_tokens": len(prefix)}


def encoding_gate(tokenizer: Any, rows: list[dict[str, Any]], tool: dict[str, Any], system_prompt: str) -> dict[str, Any]:
    """Verify the encoding before any GPU work.

    Three checks:
      1. the chat template renders the frozen contract at all, and is
         prefix-stable, on a sample of rows;
      2. if TRAIN_EXPECTED_PROMPT_TOKENS is set (measured from the serving
         endpoint for the same system prompt + tool + a fixed request), the
         prompt token count must match, otherwise train and serve disagree;
      3. the length budget: every row must fit max_seq_length, since right
         truncation would silently cut the assistant target.
    """
    sample = rows[: max(1, min(8, len(rows)))]
    lengths: list[int] = []
    measured_prompt_tokens: list[int] = []
    for row in sample:
        encoded = encode_row(tokenizer, to_messages(row, system_prompt), tool)
        lengths.append(len(encoded["input_ids"]))
        measured_prompt_tokens.append(encoded["prompt_tokens"])
    log(
        f"encoding gate sample={len(sample)} tokens_min={min(lengths)} "
        f"tokens_max={max(lengths)} prompt_tokens={sorted(set(measured_prompt_tokens))}"
    )

    if EXPECTED_PROMPT_TOKENS:
        # Either "N" (compared with TRAIN_TOKEN_TOLERANCE) or "MIN-MAX", the range
        # the serving endpoint reported for this contract. The range form is the
        # honest one: the prompt length varies with the user request, so a single
        # expected value only ever matches one row.
        raw = EXPECTED_PROMPT_TOKENS.strip()
        tolerance = int(os.environ.get("TRAIN_TOKEN_TOLERANCE", "8"))
        bounds = raw.split("-", 1)
        low, high = (int(bounds[0]), int(bounds[1])) if len(bounds) == 2 else (
            int(raw) - tolerance,
            int(raw) + tolerance,
        )
        outside = sorted({value for value in measured_prompt_tokens if not low <= value <= high})
        if outside:
            raise RuntimeError(
                f"tokenizer/endpoint disagreement: local prompt tokens {outside} fall "
                f"outside the endpoint's range {low}-{high} for the same contract. Fix "
                "the template or the pinned tokenizer before training "
                "(see docs/encoding-gate.md)."
            )
        log(f"prompt token parity OK local={sorted(set(measured_prompt_tokens))} endpoint_range={low}-{high}")

    all_lengths = [
        len(encode_row(tokenizer, to_messages(row, system_prompt), tool)["input_ids"]) for row in rows
    ]
    over = sum(1 for value in all_lengths if value > MAX_SEQ_LENGTH)
    report = {
        "token_length_max": max(all_lengths),
        "token_length_mean": round(sum(all_lengths) / len(all_lengths), 1),
        "token_length_over_max_seq": over,
        "max_seq_length": MAX_SEQ_LENGTH,
        "sampled_encoding": lengths,
    }
    log(
        f"token lengths max={report['token_length_max']} mean={report['token_length_mean']} "
        f"over_max_seq={over} max_seq_length={MAX_SEQ_LENGTH}"
    )
    if over:
        raise RuntimeError(
            f"{over}/{len(all_lengths)} rows exceed TRAIN_MAX_SEQ_LENGTH={MAX_SEQ_LENGTH}; "
            "raise the limit or shorten the contract prompt before training"
        )
    return report


def versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in (
        "torch",
        "transformers",
        "trl",
        "datasets",
        "unsloth",
        "unsloth_zoo",
        "accelerate",
        "peft",
        "bitsandbytes",
        "tiktoken",
    ):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "missing"
    return out


def memory_report() -> dict[str, Any]:
    import torch

    report: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_visible": torch.cuda.device_count(),
    }
    if torch.cuda.is_available():
        report["peak_vram_bytes"] = int(torch.cuda.max_memory_allocated())
        report["peak_vram_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    report["peak_host_rss_kb"] = int(line.split()[1])
    except OSError:
        pass
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith(("MemTotal:", "MemAvailable:")):
                    key, value = line.split()[:2]
                    report[("host_" + key.lower().rstrip(":")) + "_kb"] = int(value)
    except OSError:
        pass
    return report


def adapter_hashes(adapter_dir: Path) -> dict[str, str]:
    return {
        str(path.relative_to(adapter_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(adapter_dir.rglob("*"))
        if path.is_file()
    }


def write_manifest(payload: dict[str, Any]) -> Path:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    # The probe walks several sequence lengths in one job; each stage must keep its
    # own manifest, otherwise the measurement that decides the run is lost.
    suffix = f"_{MAX_SEQ_LENGTH}" if MODE == "probe" else ""
    path = ARTIFACTS_DIR / f"run_manifest_{MODE}{suffix}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"manifest written {path}")
    return path


def build_model():
    from unsloth import FastLanguageModel

    model_source, revision = resolve_model_path()
    kwargs: dict[str, Any] = {
        "model_name": model_source,
        "max_seq_length": MAX_SEQ_LENGTH,
        "load_in_4bit": True,
        "load_in_8bit": False,
        "full_finetuning": False,
        "token": HF_TOKEN,
    }
    if revision:
        kwargs["revision"] = revision
    if OFFLOAD_LAYERS:
        kwargs["offload_layers"] = OFFLOAD_LAYERS
    model, tokenizer = FastLanguageModel.from_pretrained(**kwargs)
    return model, tokenizer


def attach_lora(model: Any) -> tuple[Any, dict[str, int]]:
    from unsloth import FastLanguageModel

    kwargs: dict[str, Any] = {
        "r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": 0,
        "bias": "none",
        "use_gradient_checkpointing": "unsloth",
        "random_state": SEED,
        "target_modules": ATTENTION_MODULES,
    }
    if EXPERT_LORA:
        # 3D expert stacks are parameters, not modules.
        kwargs["target_parameters"] = ["gate_up_proj", "down_proj"]
        log("expert-stack LoRA enabled (heavy path; check the probe numbers)")
    model = FastLanguageModel.get_peft_model(model, **kwargs)
    trainable, total = model.get_nb_trainable_parameters() if hasattr(model, "get_nb_trainable_parameters") else (0, 0)
    log(f"LoRA attached r={LORA_R} alpha={LORA_ALPHA} modules={','.join(ATTENTION_MODULES)}")
    log(f"trainable params={trainable} of {total} ({100 * trainable / max(total, 1):.4f}%)")
    # get_peft_model returns a new wrapper; the caller must rebind to it, or the
    # trainer receives the bare quantized model and the quantization guard fires.
    return model, {"trainable": trainable, "total": total}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["check", "probe", "train"], default=None)
    args = parser.parse_args()
    global MODE
    if args.mode:
        MODE = args.mode

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    started_at = datetime.now(timezone.utc)
    manifest: dict[str, Any] = {
        "mode": MODE,
        "started_at": started_at.isoformat(),
        "adapter": "qwen4-35b-lora",
        "base_model": MODEL_NAME,
        "pinned_asset": {k: pinned_asset()[k] for k in ("id", "repo", "revision")},
        "mix": dataset_dirs(),
        "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": 0, "modules": ATTENTION_MODULES, "expert_lora": EXPERT_LORA},
        "max_seq_length": MAX_SEQ_LENGTH,
        "max_steps": MAX_STEPS,
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "offload_layers": OFFLOAD_LAYERS or None,
        "python_version": platform.python_version(),
        "versions": versions(),
    }
    try:
        tool, system_prompt = load_shell_contract()
        manifest["contract"] = contract_report(tool, system_prompt)
        rows = load_rows(manifest["mix"])
        manifest["rows"] = len(rows)

        if MODE == "check":
            from transformers import AutoTokenizer

            ensure_tokenizer_importable()
            tokenizer_source, tokenizer_revision = resolve_tokenizer_path()
            tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_source,
                trust_remote_code=True,
                token=HF_TOKEN,
                **({"revision": tokenizer_revision} if tokenizer_revision else {}),
            )
            manifest["encoding"] = encoding_gate(tokenizer, rows, tool, system_prompt)
            manifest["status"] = "ok"
            write_manifest(manifest)
            log("check passed: datasets, contract and tokenizer encoding are consistent")
            return 0

        from datasets import Dataset
        from trl import SFTConfig, SFTTrainer

        progress["phase"] = "load_model"
        import torch

        torch.cuda.reset_peak_memory_stats()
        model, _fast_tokenizer = build_model()
        log("model loaded")
        model, manifest["trainable"] = attach_lora(model)

        # The tokenizer FastLanguageModel returns renders through the repo's
        # compat Jinja template (tokenizer-compat/), which rejects the frozen
        # contract's string tool arguments with "Unexpected argument types.
        # Expected dict." and, per docs/encoding-gate.md, does not reproduce
        # Qwen4 token ids anyway. Encode through the remote-code tokenizer the
        # check gate validates instead, so training rows match the served ones.
        from transformers import AutoTokenizer

        ensure_tokenizer_importable()
        tokenizer_source, tokenizer_revision = resolve_tokenizer_path()
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
            trust_remote_code=True,
            token=HF_TOKEN,
            **({"revision": tokenizer_revision} if tokenizer_revision else {}),
        )
        log("tokenizer loaded through the check-gate path")

        progress["phase"] = "encode"
        encoded = []
        for row in rows:
            item = encode_row(tokenizer, to_messages(row, system_prompt), tool)
            encoded.append({"input_ids": item["input_ids"], "labels": item["labels"]})
        train_dataset = Dataset.from_list(encoded)
        too_long = sum(1 for item in encoded if len(item["input_ids"]) > MAX_SEQ_LENGTH)
        if too_long:
            raise RuntimeError(f"{too_long} rows exceed max_seq_length={MAX_SEQ_LENGTH}")
        log(f"encoded rows={len(encoded)}")

        progress["phase"] = "trainer"
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_dataset,
            args=SFTConfig(
                max_length=MAX_SEQ_LENGTH,
                packing=False,
                per_device_train_batch_size=BATCH_SIZE,
                gradient_accumulation_steps=GRAD_ACCUM,
                warmup_steps=min(10, max(1, MAX_STEPS // 10)),
                max_steps=MAX_STEPS,
                learning_rate=LEARNING_RATE,
                logging_steps=1,
                optim="adamw_8bit",
                weight_decay=0.0,
                lr_scheduler_type="linear",
                seed=SEED,
                dataset_num_proc=1,
                save_strategy="no",
                report_to="none",
            ),
        )

        progress["phase"] = "train"
        t0 = time.monotonic()
        result = trainer.train()
        elapsed = time.monotonic() - t0
        steps = max(1, int(result.global_step or MAX_STEPS))
        manifest["train"] = {
            "steps": steps,
            "elapsed_s": round(elapsed, 1),
            "seconds_per_step": round(elapsed / steps, 2),
            "final_loss": result.training_loss,
        }
        log(f"trained steps={steps} s_per_step={elapsed / steps:.2f} loss={result.training_loss}")

        progress["phase"] = "save"
        adapter_dir = ARTIFACTS_DIR / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        manifest["adapter_files"] = adapter_hashes(adapter_dir)
        log(f"adapter saved to {adapter_dir}")

        manifest["memory"] = memory_report()
        log(
            "memory "
            + " ".join(f"{key}={value}" for key, value in manifest["memory"].items())
        )
        manifest["status"] = "ok"
        return 0
    except Exception as exc:  # noqa: BLE001 - the runner needs the traceback in the log
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["traceback"] = traceback.format_exc()
        log(f"FAILED {manifest['error']}")
        raise
    finally:
        _stop_heartbeat.set()
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        try:
            write_manifest(manifest)
        except Exception:  # noqa: BLE001
            log("could not write the manifest")


if __name__ == "__main__":
    sys.exit(main())
