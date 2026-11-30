# Шаблон ролей агентов OpenCode Harness

Универсальный шаблон для переноса в любой Python-проект. Замените `{{PROJECT_NAME}}` на имя вашего проекта.

## Агенты и их ответственность

| Агент | Модель | Режим | Ответственность | Права |
|-------|--------|-------|-----------------|-------|
| plan |opencode/deepseek-v4.1-flash-free| primary | Планирование задач, исследование кода, составление планов реализации | edit: deny, shell: ask |
| architect |opencode/deepseek-v4.1-flash-free| subagent | Анализ архитектуры, технические решения, границы модулей | edit: deny, shell: deny, read: allow |
| build | — | primary | Изменение кода, создание файлов, запуск проверок | edit: ask, shell: ask |
| quality |opencode/deepseek-v4.1-flash-free| subagent | Статический анализ, форматирование, качество кода, отчёты | edit: deny, shell: allow (pytest, compileall) |
| reviewer |opencode/hy4-flash-free| subagent | Независимый Code Review, git diff, регрессии | edit: deny, shell: deny, git diff: allow |
| security |opencode/hy4-flash-free| subagent | Поиск уязвимостей, анализ зависимостей, секреты | edit: deny, shell: deny, read: allow |
| tester |opencode/deepseek-v4.1-flash-free| subagent | Запуск тестов, регрессии, предложение новых тестов | edit: deny, shell: allow (pytest) |
| compaction | — | primary | Комплектация контекста, сжатие истории | edit: deny, shell: deny |
| explore | — | subagent | Быстрый поиск файлов и кода | edit: deny, shell: deny, read: allow |
| general | — | subagent | Общие многошаговые задачи | edit: ask, shell: ask |
| summary | — | primary | Создание сводок, отчётов | edit: deny, shell: deny, read: allow |
| title | — | primary | Формирование заголовков,命名 | edit: deny, shell: deny, read: allow |

## Модель разрешений

- **edit: deny** для всех агентов, кроме `build` и `general` (edit: ask).
- **shell: deny** для analyst-агентов (architect, reviewer, security, tester, quality, compaction, explore, summary, title).
- **shell: ask** для `build`, `plan`, `general`.
- Опасные команды (`git push`, `git reset`, `git clean`, `sudo`, `rm -rf`, `curl * | *`, `wget * | *`) — **deny** на глобальном уровне.
- **read *.env / *.env.*** — **deny** (секреты защищены).
- **external_directory *** — **deny** (доступ вне проекта ограничен).
- У каждого агента есть правило `skill` — ограничение вызова дочерних агентов.

## Назначение файлов

- `opencode.json.template` — шаблон конфигурации агентов и прав (скопировать в `opencode.json` при адаптации).
- `AGENTS_TEMPLATE.md` — описание ролей агентов (данный файл).
- `QUALITY_GATES_TEMPLATE.md` — инструкция по запуску проверок.
- `AGENT_EVALUATION_TEMPLATE.md` — инструкция по оценке агентов.
- `skills/` — примеры повторно используемых навыков (SKILL.md).
- `INSTALL.md` — инструкции установки.
- `ADAPT.md` — инструкции адаптации под другой проект.

## Ограничения

- Не копируйте API-ключи и содержимое `.env`.
- Не фиксируйте локальные абсолютные пути пользователя.
- Не дублируйте весь проект — только конфигурацию Harness.
- Модели агентов выберите из бесплатных провайдеров OpenCode; платные без согласования не подключайте.