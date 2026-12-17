# Data provenance

What the training data is, where it came from, and what was deliberately left
out of this repository.

## The three families

All published data is **generated** from specs. Nothing here is a transcript.

| Family        | Spec                                               | Rows per language | What it teaches                                     |
| ------------- | -------------------------------------------------- | ----------------- | --------------------------------------------------- |
| `tasks/shell` | `train/data/tasks/spec/paraphrases.<lang>.jsonl`   | measured          | the 38 frozen evaluation tasks, paraphrased         |
| `url/shell`   | `train/data/url/spec/{slots.jsonl,phrasings.json}` | 66                | resolving a project/MR/issue URL into one command   |
| `ext/shell`   | `train/data/ext/spec/tasks.ext.jsonl`              | 36                | task-shaped prompts the frozen suite does not cover |

`tasks/shell` row counts depend on a measured baseline, not on a choice: the
baseline handoff splits the 38 tasks into stable failures (6 paraphrases each)
and controls (3 each). Rebuilding it is part of the pipeline, see
`train/data/README.md`.

Generated files are never edited by hand. Each directory carries
`dataset_manifest.json` with `source_sha256` (the specs, the frozen contract
bytes, the builder) and the tool-schema hash, and `validate_dataset.py` fails
if any of them drift.

## The frozen contract

`train/data/contracts/opencode/` holds the OpenCode serving contract as
captured bytes: the system prompt, the `shell` tool schema, and the raw request
body. Training rows and the harness `shell` mode render against these exact
bytes; their hashes appear in every dataset manifest and every run manifest.
`train/data/contracts/opencode/README.md` documents the capture and its known
drift.

## What is excluded, and why

The project also produced a corpus of real agent sessions (transcripts,
captured prompts, production probe runs) while diagnosing the tool contract.
**It is not published, and nothing derived from it is published.** It contained
a client organisation slug, real project directory names, internal hostnames,
session ids, third-party email addresses and verbatim production commands — and
renaming identifiers in a working tree does not fix that, because the raw values
stay in the git history of that repository.

Concretely excluded:

- the session corpus (`records.jsonl`, `turns.jsonl`, `errors.jsonl`, summaries);
- prompts captured from production sessions, and probe runs built from them;
- evaluation results produced against private endpoints, and any numbers whose
  build is not pinned in `assets.lock.json`.

What **is** published is the baseline this repository measured itself: per-run
`manifest.json`, `metrics.json`, `report.md` and `training_handoff.json` under
`qwen4-35b-lora/glab-eval/results/`, plus the tokenizer parity reference
`qwen4-35b-lora/train/tokenizer-parity.json`. Those carry task ids, hashes and
counts — no verbatim model output, and no endpoint beyond a container-local
alias that names the served build.

The lessons that mattered were turned into synthetic specs (the `ext/shell`
family) rather than published as data.

## The gate

`tools/scan_secrets.py` runs in CI and blocks credential shapes, PII shapes and
anything in an identifier pack. The pack (`tools/names.pack`) is intentionally
untracked: committing the private identifiers would publish them.

Adding a file that came from a session, a log, or a production endpoint is a
mistake, not a formatting problem. If you are about to add such a file, stop and
generate an equivalent from specs instead.
