# Расширение AI-провайдеров — 10.12.2026

Задание: Requesty/Cloudflare только для классификации, бесплатный режим,
production-диагностика, безопасная конфигурация и ограниченный пилот №45.
Исходное дерево чистое, HEAD `98f3d55`. Базовая регрессия: 899 passed,
11 subtests passed. Коммит и push не выполнялись.

## Реализация

- OCR: Gemini → NVIDIA NIM → Groq (curl) → OpenRouter :free → DeepSeek.
- Classification: Gemini → NVIDIA → Groq → OpenRouter → Requesty → Cloudflare → DeepSeek.
- Requesty: два разрешённых Nemotron-маршрута; `/models` подтверждает нулевые
  input/output цены всех ступеней; кэш метаданных 5 минут в клиенте.
  reasoning=none, без response_format; строгий JSON либо целый Markdown JSON-блок
  только из message.content. 403 отключает модель, не весь аккаунт.
- Cloudflare: ACCOUNT_ID + API_TOKEN, штатный OpenAI-compatible endpoint;
  GPT-OSS 120b/20b, reasoning=low; errors/success=false отклоняются.
  Neurons отдельно от токенов/USD. Вызовы требуют подтверждённого Workers Free.
- `--free-only` / `AI_FREE_ONLY=true` запрещают DeepSeek независимо от ключа,
  включая переданный в run_batch клиент. no-ai запрещает также metadata GET.
- `GROQ_TPM`: предварительный char/4 предохранитель текстовой классификации;
  TPM не входит в identity; изображения OCR так не оцениваются.
- Старый механизм совместимости кэшей сохранён; расширение цепочки принимает
  старые профили как подмножество. Параметры существующих OCR-профилей неизменны.
- `control.py`: пункты 0–12 сохранены, добавлен 13. `check_models.py` вызывает
  production-клиент без fallback; DeepSeek запрещён. Статистика в настоящем
  `alexlarin_parser/control_reports.py`: transport, reasoning, Neurons, USD/unknown,
  без двойного подсчёта attempts. GET каталога — отдельный metadata_attempts.

## Окружение

Пользователь подтвердил включение обоих новых провайдеров, Gemini Flash Lite
и тариф Cloudflare **Workers Free**. `.env` и `.env.example` сгруппированы;
секреты сохранены, защищённая резервная копия вне Git (каталог 0700, файл 0600).
OpenRouter legacy-ключ перенесён в каноническое имя, код поддерживает оба.
Дубль GEMINI_OCR_MODEL объединён; конфликт двух classification-моделей Gemini
разрешён явным ответом пользователя. DEEPSEEK_REQUEST_TIMEOUT сохранён,
READ_TIMEOUT получает прежнее фактическое значение.
Неиспользуемые POLLINATIONS_API_KEY/GROK_API_KEY/BIG_MODEL_API_KEY сохранены.
Новые настройки AI_FREE_ONLY, CLOUDFLARE_FREE_PLAN_CONFIRMED, GROQ_TPM имеют
потребителей и тесты. `.env` исключён, `.env.example` отслеживается Git.

## Пилот и ограничения

Всего новых inference: **0 OCR + 8 classification**, DeepSeek 0, скачивания 0.
Пять малых запросов: Gemini/Groq/Cloudflare/Nano Omni HTTP 200; Lightning 403.
Три полных запроса на общих 20 ранее сверенных условиях:

| Модель | HTTP | Схема | Совпадения exams/topics с прежней разметкой |
|---|---|---|---|
| Gemini 3.5 Flash Lite | 200/stop | 20/20 задач, разрешённые листья | 14/20, 9/20 |
| Cloudflare GPT-OSS 120b | 200/stop | 20/20 задач, разрешённые листья | 7/20, 7/20 |
| Requesty Nano Omni | 403 | нет результата | неизвестно |

Это не accuracy и не независимый эталон. Явные смысловые ошибки: Gemini B12
получил тему определения производной, C5 — тригонометрические параметры при
радикальном уравнении; Cloudflare B12 — биссектриса, C4 — производная при
геометрическом условии. Качество новых классификаций не одобрено.
Groq подтвердил 8000 TPM: полный пакет ~25–27 тыс. токенов, BLOCKED_BY_TPM
без HTTP. Requesty Lightning сохраняется default по заданию, несмотря на 403;
Nano не подставляется автоматически. Причина full 403 Nano не установлена.

Прежние OCR/классификационные доказательства NVIDIA, Groq, OpenRouter и Gemini
на №45 сохранены в reports/pilot_45/. Их ошибки качества не исправлялись догадками.
Новый полный живой OCR/цепочка не запускались: нет подтверждённого остатка квот
всех маршрутов, уже есть профильные доказательства OCR, повторная классификация
нарушила бы бюджет 1 full/model. Вместо этого выполнен изолированный полный
офлайн replay №45: Excel + ZIP/CRC, 20 задач, 0+0 HTTP, NEEDS_REVIEW.
Это replay прежних кэшей, а не новый AI-результат. Исходная выдача №45 сохранена.

Локальная пересборка №51 с guard requests/socket/curl: 0+0 AI, 0 скачиваний;
source/cache/env неизменны, значения Excel прежние, ZIP/CRC проверены.
Исходные готовые Excel/ZIP восстановлены побайтно. Для чтения точной исторической
identity передан GEMINI_CLASSIFICATION_MODEL=gemini-3.5-flash только процессу.
Переход Flash → Lite — существенное изменение, совместимость не ослаблялась.
Статус replay NEEDS_REVIEW: отсутствует подходящая содержательная сверка.

## Проверки и передача контекста

46 новых сценариев в tests/test_provider_expansion.py: настройки, отсутствующие
ключи/Account ID, payload, порядок этапов, fallback, E/T-валидация настоящего
pipeline, лимиты/cooldown после пересоздания клиента, запрет платных/непроверенных
маршрутов, no-ai, identity/старый кэш, usage/Neurons/стоимость, статистика.
Тесты старой диагностики учитывают 7 звеньев только в классификации.
Новые файлы, provider.py и check_models.py проходят полный Ruff; в остальных
изменённых старых файлах остаются прежние 22 некритических замечания.
Итог: **945 passed, 11 subtests passed**; обязательные Quality Gates пройдены
(exit 0), compileall и diff --check — PASS. Точные команды и логи — в локальном
`reports/provider_expansion/summary.md` и логах final_pytest.log/quality_gates.log.
compileall и git diff --check выполнены. Подробный .agents/agents.md не менялся.

Следующий этап при отдельном поручении: выяснить Requesty full 403, проверить
причины систематических смысловых ошибок классификаторов; не ослаблять валидатор,
не менять CSV/AI-кэши и не повторять inference без нового бюджета пользователя.
Cloudflare подтверждение следует отозвать при переходе аккаунта на Workers Paid.
