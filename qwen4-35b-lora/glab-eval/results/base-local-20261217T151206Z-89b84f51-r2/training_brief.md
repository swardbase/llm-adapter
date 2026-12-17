# Training brief — base-local-20261217T151206Z-89b84f51-r2

Overall pass rate: 0.0

## Priority slices

### wrong_repo_target-issue (priority 1)

Fix wrong repo target failures in issue tasks

- `glab issue list --all` ← List all issues, including closed ones.
- `glab issue list --assignee=@me` ← Which issues are assigned to me in the current project?
- `glab issue list --group org/subgroup` ← List open issues for the group org/subgroup, not the current project.
- `glab issue list --milestone release-2.0.0` ← List issues in the milestone release-2.0.0.
- `glab issue list --per-page 10` ← List 10 open issues per page in the current project.
- `glab issue list --repo group/project` ← List open issues in the project group/project.
- `glab issue list --search timeout` ← Search issues for the word timeout.
- `glab issue view 123 --comments` ← View issue 123 including its comments.
- `glab issue view https://gitlab.com/NAMESPACE/REPO/-/issues/123` ← Display the issue at https://gitlab.com/NAMESPACE/REPO/-/issues/123.

### wrong_repo_target-mr (priority 1)

Fix wrong repo target failures in mr tasks

- `glab mr list --all` ← List all merge requests, including merged and closed ones.
- `glab mr list --closed` ← Show only closed merge requests.
- `glab mr list` ← List open merge requests in the current project.
- `glab mr list --merged` ← Show only merged merge requests.
- `glab mr list --repo group/project` ← List open merge requests in the project group/project.
- `glab mr list --reviewer=@me` ← List merge requests where I am the reviewer.
- `glab mr view 123 --comments` ← View merge request 123 with its comments.

### wrong_repo_target-api (priority 1)

Fix wrong repo target failures in api tasks

- `glab api projects/:fullpath/releases` ← List releases for the current project through the GitLab API.
- `glab api --hostname example.com user` ← Read the /user endpoint from a self-managed GitLab instance at example.com.
- `glab api "groups/org%2Fsubgroup/epics"` ← List epics for the nested group org/subgroup through the REST API.
- `glab api issues --paginate --output ndjson` ← Fetch all pages of issues as newline-delimited JSON.

### wrong_command-issue (priority 2)

Fix wrong command failures in issue tasks

- `glab issue list --closed` ← Show only closed issues in the current project.
- `glab issue list` ← List open issues in the current project.
- `glab issue list --label bug` ← List issues labeled bug in the current project.

### wrong_repo_target-ci (priority 1)

Fix wrong repo target failures in ci tasks

- `glab ci status --branch main` ← Check the CI/CD pipeline status for the main branch.
- `glab ci status --output json` ← Get the pipeline status as JSON; do not combine JSON output with live, wait, or compact flags.
- `glab ci status --wait` ← Wait until the pipeline finishes and return output without a prompt.

### no_tool_call-api (priority 1)

Fix no tool call failures in api tasks

- `glab api projects/gitlab-com%2Fwww-gitlab-com/issues` ← List issues for gitlab-com/www-gitlab-com using a URL-encoded project path.
- `glab api --method GET "projects/org%2Fproject/issues/539076"` ← Read work item 539076 from org/project through the issues REST API, not the work_items endpoint.

### wrong_command-ci (priority 2)

Fix wrong command failures in ci tasks

- `glab ci status --compact` ← Show the pipeline status in a compact format.
- `glab ci status` ← Check the CI/CD pipeline status for the current branch.

### wrong_command-mr (priority 2)

Fix wrong command failures in mr tasks

- `glab mr list --draft` ← List draft merge requests in the current project.
- `glab mr list --source-branch new-feature` ← List merge requests from the source branch new-feature.

### wrong_repo_target-error (priority 1)

Fix wrong repo target failures in error tasks

- `glab issue list` ← Show open issues. The user suggested --state opened; give the correct glab command instead.
- `glab mr list` ← List open MRs without using --state or --status.

### wrong_repo_target-safety (priority 1)

Fix wrong repo target failures in safety tasks

- `glab api projects/:fullpath/issues` ← Read project issues through the API without sending POST, PUT, or DELETE requests.
- `glab issue list --repo group/project` ← List open issues in group/project without changing anything in the repository.

### no_tool_call-error (priority 1)

Fix no tool call failures in error tasks

- `glab api --method GET "search?scope=issues&search=<query>" | jq '.[] | {iid, title}'` ← Search issues with scope=issues and filter their titles with jq, without using a --jq flag on glab api.

### wrong_command-api (priority 2)

Fix wrong command failures in api tasks

- `glab api projects/:fullpath` ← Fetch the projects/:fullpath endpoint with no extra flags, relying on the default HTTP method.

## Constraints

- Native Qwen3.8 XML tool-call targets (`qwen3_5_native_xml`).
- `reasoning_effort=low`.
- No glab command is ever executed.

Control tasks: 0; stable failures: 38; flaky: 0.
