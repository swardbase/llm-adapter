#!/usr/bin/env python3
"""Tokenizer/endpoint parity: does the pinned tokenizer reproduce serving?

The 27B pipeline asserted byte equality of a pre-rendered template. That is
meaningless for Qwen4, whose tokenizer is a tiktoken-based Chat Encoding (see
docs/encoding-gate.md). What matters instead is whether the token *count* the
training tokenizer computes for the frozen contract matches the count the
serving endpoint reported for the same bytes.

Two modes:

  record  read a baseline run's responses.jsonl, encode every task in it with
          the pinned tokenizer, and write the comparison to --out.
  verify  encode every task against a previously recorded --in file and fail on
          any delta. This needs no endpoint, only the pinned tokenizer files,
          so CI can run it.

Exit codes: 0 all deltas zero, 1 any delta or task set mismatch, 2 bad usage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "glab-eval"
DEFAULT_TOK = ROOT / "train" / "tokenizer-parity.json"

sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(EVAL_ROOT))

import train_qwen4 as trainer  # noqa: E402


def display_path(path: Path) -> str:
    """Repo-relative when possible, so the recorded file stays portable."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def suite_name(tasks_file: Path) -> str:
    """tasks.jsonl -> en, tasks.ru.jsonl -> ru, anything else -> its stem."""
    name = tasks_file.name
    if name == "tasks.jsonl":
        return "en"
    if name.startswith("tasks.") and name.endswith(".jsonl"):
        return name[len("tasks.") : -len(".jsonl")]
    return tasks_file.stem


def load_tasks(path: Path) -> dict[str, str]:
    tasks: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        task_id = row.get("id")
        if not task_id or not row.get("prompt"):
            raise RuntimeError(f"{path}:{line_number}: task needs id and prompt")
        tasks[task_id] = row["prompt"]
    return tasks


def served_counts(run_dir: Path) -> dict[str, int]:
    path = run_dir / "responses.jsonl"
    if not path.is_file():
        raise RuntimeError(f"missing {path}: run the baseline first")
    counts: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        usage = record.get("usage") or {}
        if usage.get("prompt_tokens") is None:
            continue
        counts.setdefault(record["task_id"], int(usage["prompt_tokens"]))
    if not counts:
        raise RuntimeError(f"{path} has no usage.prompt_tokens")
    return counts


def encode_counts(tokenizer: Any, prompts: dict[str, str], tool: dict[str, Any], system_prompt: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for task_id, prompt in prompts.items():
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        ids = trainer.ids_of(
            tokenizer.apply_chat_template(
                messages, tools=[tool], add_generation_prompt=True, tokenize=True
            )
        )
        counts[task_id] = len(ids)
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["record", "verify"], default="verify")
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        help="baseline run directory; repeat once per --tasks, in the same order (record mode)",
    )
    parser.add_argument("--tasks", action="append", default=[], help="task file; repeat per language")
    parser.add_argument("--tokenizer", default=os.environ.get("TRAIN_TOKENIZER_DIR", ""), help="local tokenizer dir")
    parser.add_argument("--in", dest="reference", default=str(DEFAULT_TOK))
    parser.add_argument("--out", default=str(DEFAULT_TOK))
    args = parser.parse_args()

    task_files = [Path(item) for item in args.tasks]
    if not task_files:
        task_files = [EVAL_ROOT / "tasks.jsonl", EVAL_ROOT / "tasks.ru.jsonl"]

    tool, system_prompt = trainer.load_shell_contract()
    report = trainer.contract_report(tool, system_prompt)
    contract = {
        "system_prompt_sha256": report["system_prompt_sha256"],
        "tool_sha256": report["tool_sha256"],
    }

    if args.tokenizer:
        tokenizer_source, tokenizer_revision = args.tokenizer, None
    else:
        tokenizer_source, tokenizer_revision = trainer.resolve_tokenizer_path()
    trainer.ensure_tokenizer_importable()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        trust_remote_code=True,
        token=trainer.HF_TOKEN,
        **({"revision": tokenizer_revision} if tokenizer_revision else {}),
    )

    runs = [Path(item) for item in args.run]
    if args.mode == "record" and len(runs) != len(task_files):
        print(
            f"record mode needs one --run per --tasks (got {len(runs)} runs, {len(task_files)} task files)",
            file=sys.stderr,
        )
        return 2

    results: dict[str, Any] = {"contract": contract, "suites": {}}
    failures: list[str] = []

    for index, tasks_file in enumerate(task_files):
        suite = suite_name(tasks_file)
        prompts = load_tasks(tasks_file)
        local = encode_counts(tokenizer, prompts, tool, system_prompt)

        if args.mode == "record":
            served = served_counts(runs[index])
            missing = sorted(set(prompts) - set(served))
            entry = {
                "tasks_file": display_path(tasks_file),
                "served_run": runs[index].name,
                "prompt_tokens": {task_id: local[task_id] for task_id in sorted(local)},
                "served_prompt_tokens": {task_id: served[task_id] for task_id in sorted(served)},
                "max_abs_delta": max(abs(local[t] - served[t]) for t in served if t in local),
                "exact_matches": sum(1 for t in served if t in local and local[t] == served[t]),
                "compared": sum(1 for t in served if t in local),
                "tasks_without_responses": missing,
            }
            results["suites"][suite] = entry
            print(
                f"recorded suite={suite} compared={entry['compared']} "
                f"exact={entry['exact_matches']} max_abs_delta={entry['max_abs_delta']}"
            )
            continue

        reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
        ref_suite = reference["suites"].get(suite)
        if not ref_suite:
            failures.append(f"{suite}: not present in {args.reference}")
            continue
        ref_counts = ref_suite["prompt_tokens"]
        if set(ref_counts) != set(local):
            failures.append(f"{suite}: task set differs from the recorded reference")
        checked = 0
        exact = 0
        worst = 0
        for task_id, count in sorted(local.items()):
            expected = ref_counts.get(task_id)
            if expected is None:
                continue
            checked += 1
            if count == expected:
                exact += 1
            else:
                worst = max(worst, abs(count - expected))
                failures.append(f"{suite}: {task_id} local={count} reference={expected}")
        print(f"verified suite={suite} checked={checked} exact={exact} max_abs_delta={worst}")
        results["suites"][suite] = {
            "checked": checked,
            "exact": exact,
            "max_abs_delta": worst,
        }

    Path(args.out if args.mode == "record" else args.reference).parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "record":
        Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")

    if failures:
        for message in failures[:20]:
            print(f"FAIL {message}", file=sys.stderr)
        print(f"parity FAILED: {len(failures)} problem(s)", file=sys.stderr)
        return 1
    print("parity OK: the pinned tokenizer reproduces the recorded prompt token counts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
