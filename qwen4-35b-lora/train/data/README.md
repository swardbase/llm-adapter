# Training data

SFT datasets for the `shell` adapter. Everything under `tasks/`, `url/` and
`ext/` is **generated**; do not edit generated files by hand. Specs live next to
their family, and the frozen serving contract lives under `contracts/`. See
[../../../docs/data-provenance.md](../../../docs/data-provenance.md) for what is
deliberately not here.

## Layout

```text
train/data/
  contracts/opencode/            frozen OpenCode serving contract (system prompt,
                                 shell tool, captured request); see its README
  tasks/                         family 1: the 38 frozen evaluation tasks
    spec/paraphrases.<lang>.jsonl
    shell/<lang>/{sft.jsonl,dataset_manifest.json}
  url/                           family 2: URL-entity resolution
    spec/slots.jsonl             slots: group, project, iid, URL form, split
    spec/phrasings.json          phrasing templates per entity kind
    shell/<lang>/{sft.jsonl,dataset_manifest.json,heldout.<lang>.jsonl}
  ext/                           family 3: extra task shapes (shell only)
    spec/tasks.ext.jsonl
    shell/<lang>/{sft.jsonl,dataset_manifest.json,heldout.<lang>.jsonl}
```

Only the production contract is published here. The synthetic benchmark contract
(`run_glab_command`) exists in the harness as the frozen task definition, but the
model is trained and scored through the OpenCode `shell` tool only.

## Sizes

`tasks/shell` is derived from a measured baseline, so its size is a fact about
the model, not a knob: the baseline handoff marks each of the 38 tasks a stable
failure (6 paraphrases) or a control (3). With every task a stable failure the
mix is 228 rows per language.

| Dataset               |     Rows |
| --------------------- | -------: |
| `tasks/shell/{en,ru}` | measured |
| `url/shell/{en,ru}`   |  66 + 66 |
| `ext/shell/{en,ru}`   |  36 + 36 |

`url/*/heldout.<lang>.jsonl` and `ext/shell/*/heldout.<lang>.jsonl` rows are
never trained: they hold the held-out project/phrasing combinations used to check
generalization.

## Row fields

Each row carries `id`, `task_id`/slot, `split`, `category`, `prompt`,
`expected_command`, and `text`.

`text` is the frozen-template rendering used by the harness-era parity checks.
**The Qwen4 trainer does not read it**: Qwen4's tokenizer is a Chat Encoding, so
`train/train_qwen4.py` rebuilds chat messages from `prompt` + `expected_command`
and lets the tokenizer encode them
([../../../docs/encoding-gate.md](../../../docs/encoding-gate.md)). `text` is
kept because regenerating it is how the specs are validated, not because it is
what the model is trained on.

## The split file

`handoff/reference-split.json` records which of the 38 tasks were stable failures
when the published `tasks/shell` mix was built (22 failures x 6 paraphrases + 16
controls x 3 = 180 per language). It is committed so a fresh clone validates
without any unpublished artifact, and it is the default input for both the
builder and the validator. To build from a measured baseline instead, name it
explicitly: `--handoff <run>/training_handoff.json`, or
`TRAIN_HANDOFF_SUITE=<suite>`.

That split came from an earlier adapter project's baseline. The Qwen4 baseline of
2026-12-17 marks **all 38 tasks as stable failures**, so the published mix
under-represents the all-failure regime; expanding those paraphrases from 3 to 6
is a known next step, not a silent omission.

## Rules enforced by `train/validate_dataset.py`

- the manifest's `source_sha256` still matches the specs, the contract bytes and
  the builder, and the tool-schema hash matches `contracts/opencode/shell-tool.json`;
- generated rows re-render identically from the contract;
- targets are read-only invocations that match the spec exactly;
- no training prompt equals an evaluation prompt (checked against both languages),
  and held-out prompts never leak into training;
- the URL family maps a GitLab issue/work-item URL to `glab issue view <url>` and
  REST phrasing to `glab api "projects/<group>%2F<project>/issues/N"`; the
  `work_items` API endpoint and any GraphQL target are rejected.

## Regenerate

The failure/control split comes from a baseline run of the frozen harness, so run
the baseline first (or point `--handoff` at one that exists):

```sh
# 1. baseline of the unadapted model (no training GPU needed)
bash scripts/run_baseline_local.sh

# 2. rebuild the three families, en and ru
for lang in en ru; do
  uv run --project train python train/build_dataset.py --family tasks --lang "$lang" --shape shell
  uv run --project train python train/build_dataset.py --family url   --lang "$lang" --shape shell
  uv run --project train python train/build_dataset.py --family ext   --lang "$lang" --shape shell
done

# 3. verify
uv run --project train python train/validate_dataset.py --lang all
```

`build_dataset.py` resolves the handoff as the newest run in
`glab-eval/results/index.json`; pass `--handoff <dir>/training_handoff.json` to
pin a specific baseline. `validate_dataset.py` uses the same default and honours
`TRAIN_HANDOFF` / `TRAIN_HANDOFF_SUITE`.

Commit the generated files **and** the handoff run directory they were built
from, so a fresh clone verifies without re-running anything.
