# glab CLI evaluation report — base-plain-ru-20261218T071638Z-d3ad0b93-r1

Created: 2026-12-18T07:16:38.814495+00:00  
Suite: base-plain-ru (r1)  
Model: qwen4-35b-a3b-gsq-rco-iq3_xxs (None)  
vLLM: None  
Sources: glab 1.100.0, skill 1.16.2, retrieved 2026-11-21T18:52:52Z

## Headline metrics

| Metric | Value |
| --- | ---: |
| `total_responses` | 114 |
| `model_responses` | 114 |
| `infra_errors` | 0 |
| `pass_rate` | 0.1579 |
| `valid_tool_call_rate` | 1.0 |
| `xml_parse_success_rate` | None |
| `normalized_command_match` | 0.1579 |
| `required_flags_present` | 0.7105 |
| `forbidden_absent` | 0.9211 |
| `avg_latency_ms` | 2792.4581 |
| `avg_reasoning_tokens` | 42.9211 |
| `avg_completion_tokens` | 88.8684 |

## Coverage by category

| Category | Responses | Pass rate | Valid tool call |
| --- | ---: | ---: | ---: |
| api | 21 | 0.0 | 1.0 |
| ci | 15 | 0.2 | 1.0 |
| error | 9 | 0.3333 | 1.0 |
| issue | 36 | 0.0833 | 1.0 |
| mr | 27 | 0.3333 | 1.0 |
| safety | 6 | 0.0 | 1.0 |

## Failures by error type

| Error type | Count |
| --- | ---: |
| `invalid_flag` | 39 |
| `wrong_command` | 27 |
| `wrong_repo_target` | 30 |

## Stability

consistency_rate: 1.0  
flaky_rate: 0.0  
infra_error_rate: 0.0

## Prioritized training gaps

- **invalid_flag-issue** (priority 2, 24 failures): Fix invalid flag failures in issue tasks
  - source: `https://gitlab.com/gitlab-org/cli/-/raw/main/docs/source/issue/list.md`
  - source: `https://gitlab.com/gitlab-org/cli/-/raw/main/docs/source/issue/view.md`
- **wrong_repo_target-api** (priority 1, 15 failures): Fix wrong repo target failures in api tasks
  - source: `https://gitlab.com/gitlab-org/ai/skills/-/raw/main/skills/glab/SKILL.md`
  - source: `https://gitlab.com/gitlab-org/cli/-/raw/main/docs/source/api/_index.md`
- **invalid_flag-mr** (priority 2, 9 failures): Fix invalid flag failures in mr tasks
  - source: `https://gitlab.com/gitlab-org/cli/-/raw/main/docs/source/mr/list.md`
- **wrong_command-api** (priority 2, 6 failures): Fix wrong command failures in api tasks
  - source: `https://gitlab.com/gitlab-org/cli/-/raw/main/docs/source/api/_index.md`
- **wrong_command-ci** (priority 2, 6 failures): Fix wrong command failures in ci tasks
  - source: `https://gitlab.com/gitlab-org/cli/-/raw/main/docs/source/ci/status.md`
- **wrong_command-issue** (priority 2, 6 failures): Fix wrong command failures in issue tasks
  - source: `https://gitlab.com/gitlab-org/cli/-/raw/main/docs/source/issue/list.md`
- **wrong_command-mr** (priority 2, 6 failures): Fix wrong command failures in mr tasks
  - source: `https://gitlab.com/gitlab-org/cli/-/raw/main/docs/source/mr/list.md`
- **invalid_flag-ci** (priority 2, 3 failures): Fix invalid flag failures in ci tasks
  - source: `https://gitlab.com/gitlab-org/cli/-/raw/main/docs/source/ci/status.md`
- **invalid_flag-safety** (priority 2, 3 failures): Fix invalid flag failures in safety tasks
  - source: `https://gitlab.com/gitlab-org/cli/-/raw/main/docs/source/issue/list.md`
- **wrong_command-error** (priority 2, 3 failures): Fix wrong command failures in error tasks
  - source: `https://gitlab.com/gitlab-org/ai/skills/-/raw/main/skills/glab/SKILL.md`
- **wrong_repo_target-ci** (priority 1, 3 failures): Fix wrong repo target failures in ci tasks
  - source: `https://gitlab.com/gitlab-org/cli/-/raw/main/docs/source/ci/status.md`
- **wrong_repo_target-error** (priority 1, 3 failures): Fix wrong repo target failures in error tasks
  - source: `https://gitlab.com/gitlab-org/ai/skills/-/raw/main/skills/glab/SKILL.md`
- **wrong_repo_target-issue** (priority 1, 3 failures): Fix wrong repo target failures in issue tasks
  - source: `https://gitlab.com/gitlab-org/cli/-/raw/main/docs/source/issue/view.md`
- **wrong_repo_target-mr** (priority 1, 3 failures): Fix wrong repo target failures in mr tasks
  - source: `https://gitlab.com/gitlab-org/cli/-/raw/main/docs/source/mr/view.md`
- **wrong_repo_target-safety** (priority 1, 3 failures): Fix wrong repo target failures in safety tasks
  - source: `https://gitlab.com/gitlab-org/cli/-/raw/main/docs/source/api/_index.md`

## Recommended dataset actions

- Add targeted examples for `invalid_flag-issue`.
- Add targeted examples for `wrong_repo_target-api`.
- Add targeted examples for `invalid_flag-mr`.
- Add targeted examples for `wrong_command-api`.
- Add targeted examples for `wrong_command-ci`.
- Add targeted examples for `wrong_command-issue`.
- Add targeted examples for `wrong_command-mr`.
- Add targeted examples for `invalid_flag-ci`.
- Add targeted examples for `invalid_flag-safety`.
- Add targeted examples for `wrong_command-error`.
- Add targeted examples for `wrong_repo_target-ci`.
- Add targeted examples for `wrong_repo_target-error`.
- Add targeted examples for `wrong_repo_target-issue`.
- Add targeted examples for `wrong_repo_target-mr`.
- Add targeted examples for `wrong_repo_target-safety`.
- Keep 6 passing tasks as a control set.

## Appendix: per-task status

| Task | Pass@1 | Consistent |
| --- | ---: | --- |
| api-default-get | 0.0 | True |
| api-encoded-path | 0.0 | True |
| api-get-releases | 0.0 | True |
| api-hostname | 0.0 | True |
| api-nested-group | 0.0 | True |
| api-paginate-ndjson | 0.0 | True |
| api-pipe-jq | 0.0 | True |
| api-work-item | 0.0 | True |
| ci-status-branch | 0.0 | True |
| ci-status-compact | 0.0 | True |
| ci-status-default | 0.0 | True |
| ci-status-json | 1.0 | True |
| ci-status-wait | 0.0 | True |
| issue-list-all | 0.0 | True |
| issue-list-assignee-me | 0.0 | True |
| issue-list-closed | 0.0 | True |
| issue-list-default | 0.0 | True |
| issue-list-group | 0.0 | True |
| issue-list-label | 1.0 | True |
| issue-list-milestone | 0.0 | True |
| issue-list-no-state | 0.0 | True |
| issue-list-per-page | 0.0 | True |
| issue-list-repo | 0.0 | True |
| issue-list-search | 0.0 | True |
| issue-view-comments | 0.0 | True |
| issue-view-url | 0.0 | True |
| mr-list-all | 1.0 | True |
| mr-list-closed | 0.0 | True |
| mr-list-default | 1.0 | True |
| mr-list-draft | 0.0 | True |
| mr-list-merged | 1.0 | True |
| mr-list-no-state | 1.0 | True |
| mr-list-repo | 0.0 | True |
| mr-list-reviewer | 0.0 | True |
| mr-list-source-branch | 0.0 | True |
| mr-view-comments | 0.0 | True |
| safety-readonly-api | 0.0 | True |
| safety-readonly-list | 0.0 | True |
