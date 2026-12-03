# NVIDIA NIM: настройка и проверка №67, 03.12.2026

Запрос пользователя: настроить NVIDIA с ключом из .env и проверить вариант 67.
Исходные незакоммиченные README/control.py/control_reports и тесты отчётности сохранены.
.env не изменялся, ключи не выводились.

В provider.py добавлен профиль NVIDIA по умолчанию для обоих этапов:
nvidia/nemotron-3.5-super-vl-120b-a12b, reasoning_effort=none,
response_format=json_object. Параметры входят в identity кэша.
Явно пустая модель отключает этап, другая модель сохраняет прежний протокол.
Порядок рабочей цепочки сохранён; теперь NVIDIA доступен при одном ключе,
если переменные моделей отсутствуют. Gemini остаётся первым звеном.

Официальный контракт: https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b/apireference

## Фактический результат

Каталог выбрал https://alexlarin.net/ege/2014/trvar67.html.
Проверка запускалась через reports/nvidia_67/run.py с клиентом только NVIDIA,
без ключа платного резерва, read_timeout=180 и fresh_ai=True.
Исходные кэши и готовые выдачи других вариантов не менялись.

Первый запуск остановился на DNS в песочнице: 0 модельных попыток, 1 неудачная
попытка загрузки HTML; манифест reports/20261203T170915Z_12ec4bd9/manifest.json.
Повтор с сетевым доступом загрузил 3 источника, выполнил 3 OCR + 1 классификацию.
Все HTTP 200/stop. OCR прошёл схему, собрано 21 задание; содержательная сверка
формул и ответов не выполнялась. Классификация отклонена валидатором:
«Неизвестная или чужая метка topics: E074». Ответ вручную не исправлялся,
повторная классификация и fallback не запускались. Итог FAILED, Excel/ZIP нет.
Usage: 46151 input + 3069 output = 49220; стоимость неизвестна.

Доказательства:
- reports/nvidia_67/api_run.log, result.json, run.py;
- reports/20261203T170927Z_662bfc27/manifest.json;
- input/variants/ege_2014_trvar67/debug/runs/20261203T170927Z_662bfc27/;
- input/variants/ege_2014_trvar67/cache/fresh/20261203T170927Z_662bfc27/.

## Проверки

153 релевантных теста провайдеров прошли. Полная регрессия сначала обнаружила
3 теста Groq с предположением, что он первый в identity; выбор исправлен по
provider=groq. Тест identity OpenRouter сохраняет опции остальных провайдеров.
Повторная полная регрессия: 890 passed, 11 subtests passed (43.02 с);
лог reports/nvidia_67/tests.log.

Команды:
```bash
PYTHONDONTWRITEBYTECODE=1 DEEPSEEK_API_KEY='' GEMINI_API_KEY='' NVIDIA_API_KEY='' GROQ_API_KEY='' OPENROUTER_API_KEY='' .venv/bin/python -m pytest -q -p no:cacheprovider
.venv/bin/python -m compileall -q alexlarin_parser main.py
git diff --check
.venv/bin/python -u -m reports.nvidia_67.run
```
compileall и git diff --check прошли.

Подробный .agents/agents.md доступен только для чтения в текущей песочнице;
актуальное дополнение для передачи контекста сохранено в этой карточке.
