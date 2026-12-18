#!/usr/bin/env python3
"""Hold-out generalization probe for the served Qwen4 shell adapter.

The frozen 38-task benchmark (``../glab-eval``) trains its tasks via
paraphrases, so it is a wording hold-out, not a task hold-out: the exact eval
prompts are never trained, but each task's target command is seen during
training. This probe scores the never-trained hold-out rows instead:

- ``url`` family  : held-out project/phrasing combinations (new project, new
  phrasing, varied entities) -> instance/wording generalization.
- ``ext`` family  : held-out task shapes absent from training -> task-shape
  generalization.

It reuses the harness request path (``run_eval.send_one``) so every call is
identical to the benchmark's: same frozen shell contract, same generation
settings, same parser, same retries. Pass = a valid ``shell`` tool call whose
normalized command equals the expected command. The hold-out rows carry no
``required_flags``/``forbidden_patterns``, so those benchmark checks do not
apply here.

Usage (endpoint/model/key come from the same env overrides as the harness):

  GLAB_EVAL_ENDPOINT=http://127.0.0.1:8000/v1 \
  GLAB_EVAL_MODEL=qwen4-35b-a3b-ud-q4-k-xl-lora \
  GLAB_EVAL_API_KEY=... \
    python lora-eval/probe_holdout.py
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

from common import ROOT, load_config, normalize_command, sha256_file  # noqa: E402
from run_eval import load_shell_assets, preflight, send_one  # noqa: E402

HOLDOUT_ROOT = ROOT.parent / "train" / "data"
FAMILIES = ("url", "ext")
LANGS = ("en", "ru")


def holdout_path(lang: str, family: str) -> Path:
    return HOLDOUT_ROOT / family / "shell" / lang / f"heldout.{lang}.jsonl"


def load_holdout(lang: str, family: str) -> list[dict[str, Any]]:
    path = holdout_path(lang, family)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in results:
        by_key.setdefault((record["lang"], record["family"]), []).append(record)

    per_suite: dict[str, Any] = {}
    for (lang, family), items in sorted(by_key.items()):
        passed = sum(1 for item in items if item["pass"])
        infra = sum(1 for item in items if item["status"] != "ok")
        per_suite[f"{family}-{lang}"] = {
            "tasks": len(items),
            "pass": passed,
            "pass_rate": round(passed / len(items), 4) if items else None,
            "infra_errors": infra,
        }

    # roll-up per language across families
    per_lang: dict[str, Any] = {}
    for lang in LANGS:
        items = [item for item in results if item["lang"] == lang]
        if not items:
            continue
        passed = sum(1 for item in items if item["pass"])
        per_lang[lang] = {
            "tasks": len(items),
            "pass": passed,
            "pass_rate": round(passed / len(items), 4),
        }

    error_types: dict[str, int] = {}
    for item in results:
        if item["pass"]:
            continue
        key = item["parse_error"] or item["error"] or "command_mismatch"
        error_types[key] = error_types.get(key, 0) + 1

    return {"by_suite": per_suite, "by_language": per_lang, "non_pass_reasons": error_types}


async def run(args: argparse.Namespace) -> int:
    config = load_config()
    shell = load_shell_assets(config)
    runtime = config["runtime"]
    headers = {"Authorization": f"Bearer {config['endpoint']['api_key']}"}

    # preflight uses the sync client exactly like the harness main() does.
    with httpx.Client(timeout=runtime["timeout_s"], headers=headers) as sync_client:
        preflight_info = preflight(sync_client, config)
    print(f"preflight ok: model={preflight_info['model_id']}")

    semaphore = asyncio.Semaphore(runtime["concurrency"])
    limits = httpx.Limits(max_connections=runtime["concurrency"])
    timeout = httpx.Timeout(runtime["timeout_s"])

    results: list[dict[str, Any]] = []
    async with httpx.AsyncClient(headers=headers, timeout=timeout, limits=limits) as client:
        for lang in args.langs:
            for family in args.families:
                tasks = load_holdout(lang, family)
                records = await asyncio.gather(
                    *[send_one(client, config, task, 0, "shell", shell, semaphore) for task in tasks]
                )
                for task, record in zip(tasks, records):
                    expected = normalize_command(task["expected_command"])
                    tool_ok = record.get("tool_name") == "shell"
                    match = record.get("normalized_command") == expected
                    results.append(
                        {
                            "lang": lang,
                            "family": family,
                            "task_id": task["id"],
                            "status": record.get("status"),
                            "tool_ok": tool_ok,
                            "command_match": match,
                            "pass": record.get("status") == "ok" and tool_ok and match,
                            "parse_error": record.get("parse_error"),
                            "error": record.get("error"),
                        }
                    )
        print(f"sent {len(results)} hold-out prompts")

    summary = summarize(results)

    created_at = datetime.now(timezone.utc)
    stamp = created_at.strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT.parent / "lora-eval" / "probes" / f"probe-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    probe: dict[str, Any] = {
        "created_at": created_at.isoformat(),
        "kind": "holdout-generalization",
        "endpoint": config["endpoint"]["base_url"],
        "model_id": config["endpoint"]["model_id"],
        "contract": {
            "system_prompt_sha256": shell["system_prompt_sha256"],
            "tool_sha256": shell["tool_sha256"],
        },
        "generation": config["generation"],
        "pass_criteria": "valid shell tool call and normalized command match",
        "holdout_files": {
            f"{family}-{lang}": {
                "path": str(holdout_path(lang, family).relative_to(ROOT.parent)),
                "sha256": sha256_file(holdout_path(lang, family)),
                "rows": len(load_holdout(lang, family)),
            }
            for lang in args.langs
            for family in args.families
        },
        "summary": summary,
        "tasks": results,
    }
    (out_dir / "probe.json").write_text(json.dumps(probe, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\n=== hold-out generalization ({out_dir}) ===")
    for suite, values in summary["by_suite"].items():
        print(f"  {suite:12s} pass {values['pass']}/{values['tasks']}  rate {values['pass_rate']}  infra {values['infra_errors']}")
    for lang, values in summary["by_language"].items():
        print(f"  {lang:12s} pass {values['pass']}/{values['tasks']}  rate {values['pass_rate']}")
    if summary["non_pass_reasons"]:
        print(f"  non-pass reasons: {summary['non_pass_reasons']}")
    print(f"\nwrote {out_dir / 'probe.json'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--langs", nargs="+", default=list(LANGS), choices=list(LANGS))
    parser.add_argument("--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    parser.add_argument("--out-dir", default=None)
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())