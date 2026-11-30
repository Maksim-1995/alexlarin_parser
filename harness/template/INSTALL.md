# Инструкция установки OpenCode Harness

Универсальная инструкция для подключения Harness к любому Python-проекту.

## 1. Установка OpenCode

```bash
# Установка OpenCode (если ещё не установлен)
npm install -g @opencode/ai  # или через официальный установщик
opencode --version
```

## 2. Копирование конфигурации

Скопируйте файлы шаблона в корень вашего проекта:

```bash
cp harness/template/opencode.json.template opencode.json
cp -r harness/template/skills .agents/skills  # или .opencode/skills
cp harness/template/AGENTS_TEMPLATE.md .agents/AGENTS.md
mkdir -p tools
cp harness/tools/*.py tools/  # check_opencode_config.py, quality_gates.py, agent_evaluation.py
```

## 3. Настройка агентов

Отредактируйте `opencode.json`:
- Замените `default_agent` на нужного вам агента по умолчанию.
- Настройте модели агентов в `.opencode/agents/<имя>.md` (или через `opencode` CLI).
- Проверьте, что у всех агентов есть секция `permissions`.
- Убедитесь, что review-агенты (reviewer, security) имеют `edit: deny`.

## 4. Проверка конфигурации

```bash
python tools/check_opencode_config.py
```

Должен вывести `PASS: все статические проверки конфигурации пройдены.`

## 5. Запуск Quality Gates

```bash
python tools/quality_gates.py
```

Все 7 проверок должны пройти.

## 6. Agent Evaluation (offline)

```bash
python tools/agent_evaluation.py
```

Уровень A должен пройти. Уровень B требует доступа к LLM.

## Ограничения

- Не копируйте `.env` и API-ключи.
- Не фиксируйте абсолютные пути пользователя.
- Модели агентов выбирайте из бесплатных провайдеров; платные без согласования не подключайте.