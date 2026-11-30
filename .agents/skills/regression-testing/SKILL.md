---
name: regression-testing
description: Навык для создания и запуска регрессионных тестов AlexParser: поиск существующих тестов, стратегия проверки, использование pytest, воспроизводимость результатов, запрет реальных платных API-вызовов без разрешения.
mode: subagent
---

# Навык regression-testing

## Назначение

Создаёт и запускает регрессионные тесты для AlexParser. Используется при изменении конвейера, добавлении новых проверок или после исправления дефектов, чтобы убедиться в отсутствии регрессий.

Не выполняет реальные платные API-вызовы. Все внешние модели подменяются fakes/mocks.

## Найти существующие тесты

Все тесты находятся в директории `tests/` корня проекта. Соответствие областей кода тестам (из `.agents/agents.md`, §14):

| Изменение | Основные тесты |
|-----------|----------------|
| Источники/метки/год/загрузка | `tests/test_variant_sources.py`, `tests/test_downloader.py` |
| OCR/продолжения/кэши | `tests/test_variant_ocr.py`, `tests/test_provider.py` |
| Категории/деревья/identity | `tests/test_variant_classification.py`, `tests/test_classification.py` |
| Рисунки/Excel/ZIP/публикация | `tests/test_variant_export.py`, `tests/test_exporter.py` |
| LaTeX/подпункты/текст | `tests/test_latex_format.py`, `tests/test_math_text.py`, `tests/test_task_html.py` |
| CLI/бюджет/изоляция/ошибки | `tests/test_main.py`, `tests/test_pipeline.py` |
| Legacy-разбор/542 | `tests/test_recognizer.py`, `tests/test_parser.py`, `tests/test_answers.py` |
| Provider processes / kвоты | `tests/test_provider_processes.py`, `tests/test_provider_diagnostics.py` |
| Package structure | `tests/test_package_structure.py` |
| Review regressions | `tests/test_review_regressions.py` |
| Resume variant 40 | `tests/test_resume_variant40.py` |

## Стратегия проверки

1. Выберите тесты, соответствующие изменённой области кода.
2. Запустите их до изменений, зафиксируйте базовый результат.
3. Внесите изменения.
4. Запустите тесты снова, сравните с базой.
5. Убедитесь, что нет новых падений.

## Использование pytest

Все тесты подменяют API и работают без внешних модельных API. Используйте fake/mock для API и временные каталоги для данных.

Команда полной локальной регрессии (из `.agents/agents.md`, §13):

```bash
PYTHONDONTWRITEBYTECODE=1 DEEPSEEK_API_KEY='' GEMINI_API_KEY='' NVIDIA_API_KEY='' GROQ_API_KEY='' OPENROUTER_API_KEY='' .venv/bin/python -m pytest -q -p no:cacheprovider
```

Команда для конкретной области (пример):

```bash
.venv/bin/python -m pytest -q tests/test_variant_export.py tests/test_pipeline.py
```

## Воспроизводимость результатов

- Тесты используют временные каталоги (`tmp_path`) для данных; не записывайте поверх выдач пользователя.
- Фиксируйте версии зависимостей (`requirements.txt`).
- Не вызывайте реальную модель из теста.
- Тесты реальных сохранённых артефактов пропускаются, если локальные файлы отсутствуют в клоне.
- Проверяйте компиляцию модулей: `.venv/bin/python -m compileall -q alexlarin_parser main.py`

## Запрет реальных платных API-вызовов

- Без разрешения не выполняйте вызовы к платным API (DeepSeek).
- Все модели подменяются `FakeSession`, `FakeClient`, внедрёнными функциями и `monkeypatch`.
- Пустые ключи всех провайдеров (`DEEPSEEK_API_KEY=''` и т.д.) гарантируют отсутствие сетевых вызовов.
- Если тест требует сетевой доступ, он должен быть явно обоснован и одобрен.

## Создание нового регрессионного теста

1. Определите модуль-владельца функции (например, `classification.service`).
2. Напишите тест в соответствующем файле `tests/test_*.py`.
3. Используйте monkeypatch для подмены зависимостей в модуле-владельце, не в фасаде с реэкспортами.
4. Проверьте, что тест проходит на существующем коде, затем на изменённом.
5. Убедитесь, что тест не создаёт сетевых вызовов и не пишет в `output/`, `archives/`, `reports/`.

## Отчёт после запуска

Предоставьте:
1. Выполненные команды и их результаты.
2. Список пройденных/проваленных тестов.
3. Подтверждение отсутствия сетевых вызовов к платным API.
4. Оставшиеся риски.