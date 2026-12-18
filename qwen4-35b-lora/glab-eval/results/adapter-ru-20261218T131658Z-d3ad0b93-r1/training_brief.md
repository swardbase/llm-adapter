# Training brief — adapter-ru-20261218T131658Z-d3ad0b93-r1

Overall pass rate: 0.9474

## Priority slices

### wrong_command-api (priority 2)

Fix wrong command failures in api tasks

- `glab api issues --paginate --output ndjson` ← Выведи все задачи постранично в NDJSON.

### wrong_repo_target-api (priority 1)

Fix wrong repo target failures in api tasks

- `glab api --method GET "projects/org%2Fproject/issues/539076"` ← Получи work item 539076 из org/project через issues, а не work_items.

## Constraints

- Native Qwen3.8 XML tool-call targets (`qwen3_5_native_xml`).
- `reasoning_effort=low`.
- No glab command is ever executed.

Control tasks: 36; stable failures: 2; flaky: 0.
