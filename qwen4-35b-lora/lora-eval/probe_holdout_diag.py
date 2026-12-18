#!/usr/bin/env python3
"""Re-send the failed hold-out prompts and record what the model emitted.

Reads a ``probe.json`` artifact from a hold-out probe run, re-sends every
non-passing prompt through the same frozen request path (``run_eval.send_one``)
and writes ``diagnosis.json`` next to it: the expected command, the model's
command, and a trimmed raw response for each failure. This is error analysis
only — the pass/fail numbers stay in ``probe.json``.

Usage (same env overrides as the harness):

  GLAB_EVAL_ENDPOINT=http://127.0.0.1:8000/v1 \
  GLAB_EVAL_MODEL=qwen4-35b-a3b-ud-q4-k-xl-lora \
  GLAB_EVAL_API_KEY=... \
    python lora-eval/probe_holdout_diag.py --probe-dir lora-eval/probes/probe-<stamp>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GLAB_EVAL = Path(__file__).resolve().parent.parent / "glab-eval"
sys.path.insert(0, str(GLAB_EVAL))

import httpx  # noqa: E402

from common import load_config  # noqa: E402
from run_eval import load_shell_assets, preflight, send_one  # noqa: E402
from probe_holdout import load_holdout  # noqa: E402

RAW_TEXT_LIMIT = 600


def find_row(lang: str, family: str, task_id: str) -> dict[str, Any] | None:
    for row in load_holdout(lang, family):
        if row["id"] == task_id:
            return row
    return None


async def run(args: argparse.Namespace) -> int:
    probe_path = Path(args.probe_dir) / "probe.json"
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    failures = [item for item in probe["tasks"] if not item["pass"]]
    print(f"probe {probe_path.parent.name}: {len(failures)} non-passing prompts")

    config = load_config()
    shell = load_shell_assets(config)
    runtime = config["runtime"]
    headers = {"Authorization": f"Bearer {config['endpoint']['api_key']}"}

    with httpx.Client(timeout=runtime["timeout_s"], headers=headers) as sync_client:
        preflight_info = preflight(sync_client, config)
    print(f"preflight ok: model={preflight_info['model_id']}")

    semaphore = asyncio.Semaphore(runtime["concurrency"])
    limits = httpx.Limits(max_connections=runtime["concurrency"])
    timeout = httpx.Timeout(runtime["timeout_s"])

    entries: list[dict[str, Any]] = []
    async with httpx.AsyncClient(headers=headers, timeout=timeout, limits=limits) as client:
        for item in failures:
            row = find_row(item["lang"], item["family"], item["task_id"])
            if row is None:
                entries.append({**item, "error": "holdout row not found"})
                continue
            record = await send_one(client, config, row, 0, "shell", shell, semaphore)
            raw = record.get("raw_text") or ""
            entries.append(
                {
                    "family": item["family"],
                    "lang": item["lang"],
                    "task_id": item["task_id"],
                    "prompt": row["prompt"],
                    "expected_command": row["expected_command"],
                    "model_command": record.get("model_command"),
                    "normalized_command": record.get("normalized_command"),
                    "finish_reason": record.get("finish_reason"),
                    "parse_error": record.get("parse_error"),
                    "raw_text": raw[:RAW_TEXT_LIMIT],
                }
            )
    print(f"re-sent {len(entries)} prompts")

    out_path = Path(args.probe_dir) / "diagnosis.json"
    diagnosis: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "kind": "holdout-failure-diagnosis",
        "probe": probe_path.name,
        "endpoint": config["endpoint"]["base_url"],
        "model_id": config["endpoint"]["model_id"],
        "contract": {
            "system_prompt_sha256": shell["system_prompt_sha256"],
            "tool_sha256": shell["tool_sha256"],
        },
        "entries": entries,
    }
    out_path.write_text(json.dumps(diagnosis, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-dir", required=True)
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())