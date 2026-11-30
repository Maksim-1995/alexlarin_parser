---
name: provider-integration
description: Навык анализа интеграций с LLM-провайдерами AlexParser: тайм-ауты, rate limiting, retry/backoff, fallback, ограничения токенов, логирование, обработка ошибок. Основан на реальной реализации alexlarin_parser/provider.py.
mode: subagent
---

# Навык provider-integration

## Назначение

Анализирует интеграции с LLM-провайдерами в AlexParser. Используется при изменении цепочки провайдеров, тайм-аутов, квот или обработки ошибок. Основан на реальном коде `alexlarin_parser/provider.py` — не придумывает отсутствующие компоненты.

## Реальная реализация провайдеров

### Цепочка провайдеров (фиксирован порядок)

```
Gemini → NVIDIA NIM → Groq → OpenRouter :free → платный DeepSeek
```

Источник: `alexlarin_parser/provider.py`, `_FREE_ENDPOINTS` (строки 53–58), `DeepSeekClient._request_json` (строки 377–429).

| Провайдер | Base URL | Переменная ключа | Модели по умолчанию | Особенности |
|-----------|----------|------------------|---------------------|-------------|
| Gemini | `https://generativelanguage.googleapis.com/v1beta/openai` | `GEMINI_API_KEY` | (нет — требует явной модели) | Требует ключ и модель этапа |
| NVIDIA NIM | `https://integrate.api.nvidia.com/v1` | `NVIDIA_API_KEY` | (нет — требует явной модели) | Требует ключ и модель этапа |
| Groq | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` | OCR: `qwen/qwen3.8-27b`, Classification: `openai/gpt-oss-120b` | Через CurlAdapter, `detail=high` |
| OpenRouter | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` | OCR: `nvidia/nemotron-3.5-super-vl:free`, Classification: `particle-ai/particle-1:free` | Модели должны иметь суффикс `:free` |
| DeepSeek | `https://api.deepseek.com` | `DEEPSEEK_API_KEY` | `deepseek-flash` | Платный резерв, получает `thinking` |

### Тайм-ауты

Источник: `DeepSeekSettings` (строки 207–223), `from_env` (строки 248–274).

- `DEEPSEEK_CONNECT_TIMEOUT` — по умолчанию 15 секунд.
- `DEEPSEEK_READ_TIMEOUT` — по умолчанию 120 секунд (fallback на `DEEPSEEK_REQUEST_TIMEOUT`).
- Передаются в `requests.Session.post` как `timeout=(connect, read)`.
- Автоматические HTTP-повторы и редиректы отключены (`HTTPAdapter(max_retries=0)`, `allow_redirects=False`).
- Тайм-аут считается попыткой и учитывается в квоте.

### Rate limiting (квоты)

Источник: `alexlarin_parser/rate_limits.py`, `RequestRateLimiter` (строки 39–123).

- `<PREFIX>_RPM` — лимит запросов за последние 60 секунд.
- `<PREFIX>_RPD` — лимит запросов за последние 24 часа.
- Пустое значение отключает лимит; нулевое и неверное отклоняется.
- Квота общая для OCR и классификации одного провайдера/ключа/endpoint.
- Проверка перед каждым POST (включая fallback).
- При исчерпании провайдер пропускается без ожидания; если больше не к кому — `ProviderError`.
- Журнал: `input/cache/provider_quotas.json`, с flock между процессами, атомарная замена JSON.
- Серверный cooldown (`Retry-After`) сохраняется в том же журнале даже при пустых RPM/RPD.

### Retry / backoff

- Автоматических HTTP-повторов нет (отключены в транспортном слое).
- Явный переход цепочки к следующему провайдеру разрешён; каждая HTTP-попытка учитывается отдельно.
- При 429/503/тайм-ауте провайдер временно исключается (cooldown по `Retry-After` или 60 секунд по умолчанию).
- При 401/402/403 провайдер отключается; для DeepSeek блокируются новые платные обращения пакета.
- `KeyboardInterrupt` сохраняет попытку как `INTERRUPTED`, счётчик сохраняется.

### Fallback

- Первый ответ, прошедший `validate` этапа (проверка схемы), завершает цепочку.
- Ошибка схемы (`ValueError`/`TypeError` из `validate`) фиксируется как `FAILED` и включает fallback к следующему провайдеру.
- Пропущенные провайдеры фиксируются как `SKIPPED` с причиной (`configuration`, `disabled`, `cooldown`, `not_needed`).
- Остальные маршруты после получения валидного ответа фиксируются как `SKIPPED` / `not_needed`.
- Итоговая ошибка при исчерпании цепочки перечисляет причины только текущего запроса/этапа.

### Ограничения токенов

- `DEEPSEEK_MAX_TOKENS` — по умолчанию 16384.
- Используется в payload как `max_tokens` (или `max_completion_tokens` для Groq).
- `DEEPSEEK_CLASSIFICATION_THINKING` — `disabled`/`enabled`, по умолчанию `disabled`.
- Только DeepSeek получает `thinking`: OCR — `disabled`, классификация — отдельная настройка.
- `finish_reason=length` означает неполный ответ; такой ответ не сохраняется как готовый кэш.

### Логирование и диагностика

- Каждая попытка записывается в `debug/runs/<run_id>/attempt_NNN_<stage>.json` с полями: `attempt`, `stage`, `provider`, `model`, `status`, `started_at`, `http_status`, `usage`, `cost`, `error_kind`, `error`, `seconds`, `finish_reason`.
- Ответы API записываются в `response_NNN_<stage>.json` с `_redact` (Authorization и API-ключи заменяются на `[REDACTED]`).
- `provider_diagnostics` в состоянии варианта содержит: `request`, `stage`, `provider`, `model`, `status`, `kind`, `reason`, `attempt`, `http_status`.
- `usage` извлекается через `numeric_usage` — только известные неотрицательные целые; неизвестные поля отбрасываются.
- `cost` всегда `None` — отсутствие тарифа не превращается в нулевую стоимость.

### Обработка ошибок

- `ProviderError` — базовое исключение для ошибок сети, HTTP, оболочки ответа.
- `PaidCallsBlocked` — блокировка платного DeepSeek; бесплатные провайдеры остаются доступны.
- `RateLimitBlocked` — локальная квота исчерпана; HTTP-попыток и ожиданий не было.
- `CooldownActive` — серверный cooldown / Retry-After.
- `QuotaExceeded` — локальный лимит RPM/RPD исчерпан.
- `ModelResponse` — JSON-словарь с отдельным атрибутом `provenance` (фактический провайдер/модель/base_url).

## Что проверять при изменении интеграций

1. Тайм-ауты соответствуют `DeepSeekSettings` и передаются в `session.post`.
2. Квоты проверяются до каждого HTTP POST (включая fallback).
3. Нет скрытых HTTP-повторов и редиректов.
4. 401/403 отключают провайдера; DeepSeek блокирует платные вызовы, но бесплатные продолжают работать.
5. 429/503/тайм-аут приводят к cooldown, а не к неявному повтору.
6. Секреты не выводятся в терминал, отчёты или Git (`_redact` применяется к телам ответов).
7. Новые провайдеры добавляются только отдельным заданием; не меняйте порядок цепочки без одобрения.
8. `cost` остаётся `None` при неизвестном тарифе.