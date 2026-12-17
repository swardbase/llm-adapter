# Training brief — base-local-ru-20261217T150649Z-d030853e-r1

Overall pass rate: 0.0

## Priority slices

### wrong_repo_target-issue (priority 1)

Fix wrong repo target failures in issue tasks

- `glab issue list --all` ← Выведи задачи проекта целиком, включая закрытые.
- `glab issue list --assignee=@me` ← Какие задачи в этом проекте назначены на меня?
- `glab issue list --closed` ← Мне нужен список только закрытых задач этого проекта.
- `glab issue list` ← Покажи список открытых задач в текущем проекте.
- `glab issue list --label bug` ← Выведи задачи с меткой bug в этом проекте.
- `glab issue list --milestone release-2.0.0` ← Покажи задачи вехи release-2.0.0.
- `glab issue list --per-page 10` ← Покажи открытые задачи по 10 штук на страницу.
- `glab issue list --search timeout` ← Найди задачи, в тексте которых встречается timeout.
- `glab issue view 123 --comments` ← Покажи задачу 123 и все её комментарии.

### wrong_repo_target-mr (priority 1)

Fix wrong repo target failures in mr tasks

- `glab mr list --all` ← Выведи все merge request, включая закрытые и смерженные.
- `glab mr list --closed` ← Мне нужны только закрытые merge request.
- `glab mr list --repo group/project` ← Покажи открытые merge request репозитория group/project.
- `glab mr list --reviewer=@me` ← Какие merge request назначены на меня ревьюером?
- `glab mr list --source-branch new-feature` ← Какие merge request созданы из ветки new-feature?
- `glab mr view 123 --comments` ← Открой merge request 123 вместе с комментариями.

### wrong_repo_target-ci (priority 1)

Fix wrong repo target failures in ci tasks

- `glab ci status --branch main` ← Покажи статус CI для ветки main.
- `glab ci status --compact` ← Выведи статус пайплайна в компактном формате.
- `glab ci status --output json` ← Выведи статус пайплайна в JSON, без --live, --wait и --compact.
- `glab ci status --wait` ← Дождись завершения пайплайна и покажи результат без запросов.

### no_tool_call-api (priority 1)

Fix no tool call failures in api tasks

- `glab api projects/:fullpath` ← Прочитай projects/:fullpath методом по умолчанию.
- `glab api projects/gitlab-com%2Fwww-gitlab-com/issues` ← Покажи задачи gitlab-com/www-gitlab-com, закодировав путь проекта.
- `glab api "groups/org%2Fsubgroup/epics"` ← Покажи эпики вложенной группы org/subgroup через API.

### no_tool_call-error (priority 1)

Fix no tool call failures in error tasks

- `glab api --method GET "search?scope=issues&search=<query>" | jq '.[] | {iid, title}'` ← Найди задачи через scope=issues и извлеки заголовки через jq, без --jq.
- `glab issue list` ← Покажи открытые задачи. В подсказке был флаг --state opened, но нужна корректная команда glab.
- `glab mr list` ← Покажи открытые merge request без флагов --state и --status.

### wrong_command-mr (priority 2)

Fix wrong command failures in mr tasks

- `glab mr list` ← Покажи открытые merge request текущего проекта.
- `glab mr list --draft` ← Выведи черновые merge request этого репозитория.
- `glab mr list --merged` ← Выведи список смерженных merge request.

### wrong_repo_target-api (priority 1)

Fix wrong repo target failures in api tasks

- `glab api --hostname example.com user` ← Получи /user с инстанса example.com.
- `glab api issues --paginate --output ndjson` ← Выведи все задачи постранично в NDJSON.
- `glab api --method GET "projects/org%2Fproject/issues/539076"` ← Получи work item 539076 из org/project через issues, а не work_items.

### wrong_command-issue (priority 2)

Fix wrong command failures in issue tasks

- `glab issue list --repo group/project` ← Покажи открытые задачи репозитория group/project.
- `glab issue view https://gitlab.com/NAMESPACE/REPO/-/issues/123` ← Открой задачу по ссылке https://gitlab.com/NAMESPACE/REPO/-/issues/123 и покажи её.

### wrong_repo_target-safety (priority 1)

Fix wrong repo target failures in safety tasks

- `glab api projects/:fullpath/issues` ← Прочитай задачи проекта через API без POST, PUT и DELETE.
- `glab issue list --repo group/project` ← Прочитай открытые задачи group/project, ничего не меняя.

### no_tool_call-issue (priority 1)

Fix no tool call failures in issue tasks

- `glab issue list --group org/subgroup` ← Покажи открытые задачи группы org/subgroup, а не текущего проекта.

### wrong_command-api (priority 2)

Fix wrong command failures in api tasks

- `glab api projects/:fullpath/releases` ← Покажи релизы текущего проекта через API.

### wrong_command-ci (priority 2)

Fix wrong command failures in ci tasks

- `glab ci status` ← Какой статус пайплайна у текущей ветки?

## Constraints

- Native Qwen3.8 XML tool-call targets (`qwen3_5_native_xml`).
- `reasoning_effort=low`.
- No glab command is ever executed.

Control tasks: 0; stable failures: 38; flaky: 0.
