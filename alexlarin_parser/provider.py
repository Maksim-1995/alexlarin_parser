"""Последовательная цепочка провайдеров OCR и классификации.

Клиент проверяет квоты перед каждой HTTP-попыткой, оболочку ответа
и учитывает вызовы. Проверка схем задач, кэши и решение о возобновлении остаются
в вызывающих этапах. Секрет не входит в identity и диагностические файлы.
"""

import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from threading import Lock

import requests
from requests.adapters import HTTPAdapter

from .curl_transport import CurlAdapter
from .io import atomic_json
from .model_response import ModelResponse
from .rate_limits import (
    CooldownActive,
    ProviderLimits,
    QuotaExceeded,
    RequestRateLimiter,
)
from .requests_counter import AIRequestCounter


def load_env(path):
    """Добавить KEY=value из файла в окружение, сохранив уже заданные ключи.

    Поддерживаются export, внешние кавычки и комментарии; shell-команды
    и подстановка переменных не исполняются. Отсутствующий файл пропускается,
    прочие ошибки чтения распространяются. Сам файл не изменяется.
    """
    path = Path(path)
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        if not separator or not key.strip().isidentifier():
            continue
        value = value.strip()
        if value.startswith(("\"", "'")):
            quote = value[0]
            end = value.find(quote, 1)
            if end >= 1 and (not value[end + 1:].strip() or value[end + 1:].lstrip().startswith("#")):
                value = value[1:end]
        else:
            value = value.split(" #", 1)[0].rstrip()
        os.environ.setdefault(key.strip(), value)

_FREE_ENDPOINTS = (
    ("gemini", "GEMINI", "https://generativelanguage.googleapis.com/v1beta/openai"),
    ("nvidia-nim", "NVIDIA", "https://integrate.api.nvidia.com/v1"),
    ("groq", "GROQ", "https://api.groq.com/openai/v1"),
    ("openrouter", "OPENROUTER", "https://openrouter.ai/api/v1"),
    ("requesty", "REQUESTY", "https://router.requesty.ai/v1"),
    ("cloudflare", "CLOUDFLARE", "https://api.cloudflare.com/client/v4/accounts"),
)
# Зарезервировано для временного исключения провайдеров из маршрута.
_INACTIVE_PROVIDERS = frozenset()
_ACTIVE_FREE_ENDPOINTS = tuple(
    endpoint for endpoint in _FREE_ENDPOINTS if endpoint[0] not in _INACTIVE_PROVIDERS
)
OPENROUTER_DEFAULT_MODELS = {
    "ocr": "nvidia/nemotron-3.5-super-vl:free",
    "classification": "particle-ai/particle-1:free",
}
GROQ_DEFAULT_MODELS = {
    "ocr": "qwen/qwen3.8-27b",
    "classification": "openai/gpt-oss-120b",
}
NVIDIA_DEFAULT_MODELS = {
    "ocr": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "classification": "nvidia/nemotron-3.5-super-vl-120b-a12b",
}

REQUESTY_MODELS = frozenset({
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
})
CLOUDFLARE_MODELS = frozenset({"@cf/openai/gpt-oss-120b", "@cf/openai/gpt-oss-20b"})
CLASSIFICATION_ONLY = frozenset({"requesty", "cloudflare"})


def _env_bool(name, default=False):
    value = os.environ.get(name, str(default)).strip().lower()
    if value not in {"true", "false", "1", "0"}:
        raise ValueError(f"{name}: true/false либо 1/0")
    return value in {"true", "1"}


def _endpoint(name, base_url):
    if name == "cloudflare":
        account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
        if account and not re.fullmatch(r"[a-fA-F0-9]{32}", account):
            raise ValueError("CLOUDFLARE_ACCOUNT_ID: ожидается 32-значный hex ID")
        return f"{base_url}/{account}/ai/v1" if account else ""
    return base_url


def _provider_model(prefix, stage):
    if prefix in {"REQUESTY", "CLOUDFLARE"} and stage == "ocr":
        return ""
    default = {"NVIDIA": NVIDIA_DEFAULT_MODELS, "OPENROUTER": OPENROUTER_DEFAULT_MODELS,
               "GROQ": GROQ_DEFAULT_MODELS,
               "REQUESTY": {"classification": "nvidia/nemotron-3.5-lightning-30b-a3b"},
               "CLOUDFLARE": {"classification": "@cf/openai/gpt-oss-120b"}}.get(prefix, {}).get(stage, "")
    # Явно пустая переменная отключает этап; отсутствующая выбирает профиль.
    return os.environ.get(f"{prefix}_{stage.upper()}_MODEL", default).strip()


def _request_options(provider, model, stage):
    if provider == "requesty" and model in REQUESTY_MODELS:
        return {"reasoning_effort": "none"}
    if provider == "cloudflare" and model in CLOUDFLARE_MODELS:
        return {"reasoning_effort": "low"}
    if provider == "nvidia-nim" and model == NVIDIA_DEFAULT_MODELS[stage]:
        return {"reasoning_effort": "none", "response_format": {"type": "json_object"}}
    if provider == "groq" and model == GROQ_DEFAULT_MODELS["ocr"]:
        return {"reasoning_effort": "none"}
    if provider == "openrouter" and stage == "ocr" and model == OPENROUTER_DEFAULT_MODELS["ocr"]:
        return {"reasoning": {"effort": "none"}}
    return {}


def _load_rate_limits():
    limits = []
    prefixes = [(name, prefix) for name, prefix, _ in _ACTIVE_FREE_ENDPOINTS]
    for name, prefix in [*prefixes, ("deepseek-direct", "DEEPSEEK")]:
        values = {}
        for kind in ("RPM", "RPD"):
            value = os.environ.get(f"{prefix}_{kind}", "").strip()
            if value:
                try:
                    values[kind.lower()] = int(value)
                except ValueError as error:
                    raise ValueError(f"{prefix}_{kind}: нужно положительное целое число") from error
        if values:
            limits.append(ProviderLimits(name, **values))
    return tuple(limits)


@dataclass(frozen=True)
class _FreeProvider:
    name: str
    base_url: str
    api_key: str = field(repr=False)
    ocr_model: str
    classification_model: str

    def model_for(self, stage):
        if self.name in CLASSIFICATION_ONLY and stage == "ocr":
            return ""
        return self.ocr_model if stage == "ocr" else self.classification_model


def _provider_api_key(prefix):
    """Стандартное имя ключа приоритетно; OpenRouter принимает прежнее имя."""
    variable = "CLOUDFLARE_API_TOKEN" if prefix == "CLOUDFLARE" else f"{prefix}_API_KEY"
    key = os.environ.get(variable, "").strip()
    if not key and prefix == "OPENROUTER":
        key = os.environ.get("OPEN_ROUTER_API_KEY", "").strip()
    return key


def _load_free_providers(*, include_unkeyed=False):
    providers = []
    for name, prefix, base_url in _ACTIVE_FREE_ENDPOINTS:
        api_key = _provider_api_key(prefix)
        base_url = _endpoint(name, base_url)
        if not base_url:
            continue
        ocr_model = _provider_model(prefix, "ocr")
        classification_model = _provider_model(prefix, "classification")
        if (not api_key and not include_unkeyed) or not (ocr_model or classification_model):
            continue

        if name == "openrouter" and any(
            model and not model.endswith(":free")
            for model in (ocr_model, classification_model)
        ):
            raise ValueError("Модели OpenRouter должны иметь суффикс :free")

        if name == "requesty" and classification_model and classification_model not in REQUESTY_MODELS:
            raise ValueError("Requesty: разрешены только проверяемые бесплатные маршруты")
        if name == "cloudflare" and classification_model and classification_model not in CLOUDFLARE_MODELS:
            raise ValueError("Cloudflare: разрешены только GPT-OSS 120b/20b")

        providers.append(
            _FreeProvider(name, base_url, api_key, ocr_model, classification_model)
        )
    return tuple(providers)


def _load_configuration_issues():
    """Сохранить причины пропуска этапов без значений ключей и без смены identity."""
    issues = []
    for name, prefix, _ in _ACTIVE_FREE_ENDPOINTS:
        for stage in ("ocr", "classification"):
            if name in CLASSIFICATION_ONLY and stage == "ocr":
                continue
            missing = [variable for variable in (
                f"{prefix}_API_KEY", f"{prefix}_{stage.upper()}_MODEL"
            ) if not (_provider_api_key(prefix) if variable == f"{prefix}_API_KEY"
                      else _provider_model(prefix, stage))]
            if name == "cloudflare":
                missing = [v.replace("CLOUDFLARE_API_KEY", "CLOUDFLARE_API_TOKEN") for v in missing]
                if not os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip():
                    missing.append("CLOUDFLARE_ACCOUNT_ID")
            if missing:
                issues.append((name, stage, "Не заданы: " + ", ".join(missing)))
    return tuple(issues)


def _groq_messages(messages):
    """Adapt DeepSeek's original image detail without mutating shared inputs."""
    return [
        {**message, "content": [
            {**part, "image_url": {**part["image_url"], "detail": "high"}}
            if (isinstance(part, dict) and part.get("type") == "image_url"
                and isinstance(part.get("image_url"), dict)
                and part["image_url"].get("detail") == "original") else part
            for part in message["content"]
        ]} if isinstance(message.get("content"), list) else message
        for message in messages
    ]


def _retry_delay(headers):
    value = headers.get("Retry-After")
    if not value:
        return 60

    try:
        return max(1, int(value))
    except ValueError:
        pass

    try:
        retry_at = parsedate_to_datetime(value)
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        return max(1, (retry_at - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return 60


def _request_exceeds_limit(message):
    """Отличить временный ITPM-лимит Groq от слишком большого запроса."""
    match = re.search(r"Limit\s+[=:]?\s*(\d+).*?Requested\s+(\d+)", message, re.IGNORECASE | re.DOTALL)
    return bool(match) and int(match.group(2)) > int(match.group(1))


def _redact(value, api_key):
    if isinstance(value, str):
        return value.replace(api_key, "[REDACTED]")
    if isinstance(value, list):
        return [_redact(item, api_key) for item in value]
    if isinstance(value, dict):
        return {
            _redact(key, api_key): _redact(item, api_key)
            for key, item in value.items()
        }
    return value


@dataclass(frozen=True)
class DeepSeekSettings:
    """Неизменяемые настройки транспорта и рендеринга OCR.

    Тайм-ауты заданы в секундах, dpi — разрешение изображений страниц.
    Thinking OCR всегда отключён, классификация имеет отдельную настройку.
    Ключ скрыт из repr; публичная identity содержит только параметры модели,
    влияющие на совместимость кэшей. DPI учитывается этапом OCR отдельно.
    """
    api_key: str = field(default="", repr=False)
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    connect_timeout: float = 15
    read_timeout: float = 120
    classification_thinking: str = "disabled"
    max_tokens: int = 16384
    groq_max_tokens: int = 1000
    dpi: int = 300
    free_providers: tuple[_FreeProvider, ...] = ()
    rate_limits: tuple[ProviderLimits, ...] = ()
    rate_limit_path: Path | None = None
    configuration_issues: tuple[tuple[str, str, str], ...] = ()
    no_ai: bool = False
    cache_providers: tuple[_FreeProvider, ...] | None = None
    free_only: bool = False
    cloudflare_free_plan_confirmed: bool = False
    groq_tpm: int | None = None


    def __post_init__(self):
        """Отклонить неверный thinking, неположительные лимиты и не-HTTPS URL."""
        # Ограничение действует также для программно созданных клиентов.
        # Identity должна описывать только достижимых участников цепочки.
        object.__setattr__(self, "free_providers", tuple(
            provider for provider in self.free_providers
            if provider.name not in _INACTIVE_PROVIDERS
        ))
        if self.classification_thinking not in {"disabled", "enabled"}:
            raise ValueError("DEEPSEEK_CLASSIFICATION_THINKING: disabled либо enabled")
        if min(self.connect_timeout, self.read_timeout, self.max_tokens, self.dpi) <= 0:
            raise ValueError("Тайм-ауты, DPI и max_tokens должны быть положительными")
        if type(self.groq_max_tokens) is not int or self.groq_max_tokens <= 0:
            raise ValueError("GROQ_MAX_TOKENS: нужно положительное целое число")
        if not self.base_url.startswith("https://"):
            raise ValueError("DEEPSEEK_BASE_URL должен использовать HTTPS")
        if self.groq_tpm is not None and (type(self.groq_tpm) is not int or self.groq_tpm <= 0):
            raise ValueError("GROQ_TPM: нужно положительное целое число")
        names = [limit.provider for limit in self.rate_limits]
        if len(names) != len(set(names)) or set(names) - {"deepseek-direct", *(p[0] for p in _FREE_ENDPOINTS)}:
            raise ValueError("Квоты должны задаваться один раз для каждого известного провайдера")

    @classmethod
    def from_env(cls, base_dir=None, no_ai=False, free_only=False):
        """Собрать настройки транспорта, провайдеров и квот без обращения к API.

        Если base_dir задан, сначала прочитать его .env через load_env;
        существующие переменные окружения сохраняют приоритет. Неверные
        числа и значения настроек вызывают ValueError при создании объекта.
        no_ai запрещает любые HTTP-запросы к AI-провайдерам.
        """
        if base_dir is not None:
            load_env(Path(base_dir) / ".env")
        rate_limits = _load_rate_limits()
        try:
            groq_max_tokens = int(os.environ.get("GROQ_MAX_TOKENS", "1000"))
        except ValueError as error:
            raise ValueError("GROQ_MAX_TOKENS: нужно положительное целое число") from error
        return cls(
            api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
            base_url=os.environ.get("DEEPSEEK_BASE_URL", cls.base_url).rstrip("/"),
            model=os.environ.get("DEEPSEEK_MODEL", cls.model),
            connect_timeout=float(os.environ.get("DEEPSEEK_CONNECT_TIMEOUT", "15")),
            read_timeout=float(os.environ.get("DEEPSEEK_READ_TIMEOUT",
                                               os.environ.get("DEEPSEEK_REQUEST_TIMEOUT", "120"))),
            classification_thinking=os.environ.get("DEEPSEEK_CLASSIFICATION_THINKING", "disabled"),
            max_tokens=int(os.environ.get("DEEPSEEK_MAX_TOKENS", "16384")),
            groq_max_tokens=groq_max_tokens,
            dpi=int(os.environ.get("OCR_DPI", "300")),
            free_providers=_load_free_providers(),
            configuration_issues=_load_configuration_issues(),
            rate_limits=rate_limits,
            rate_limit_path=(Path(base_dir) / "input" / "cache" / "provider_quotas.json"
                             if base_dir is not None else None),
            no_ai=no_ai,
            free_only=_env_bool("AI_FREE_ONLY") or free_only,
            cloudflare_free_plan_confirmed=_env_bool("CLOUDFLARE_FREE_PLAN_CONFIRMED"),
            groq_tpm=int(os.environ["GROQ_TPM"]) if os.environ.get("GROQ_TPM", "").strip() else None,
            cache_providers=_load_free_providers(include_unkeyed=True),
        )

    def identity(self, stage):
        """Вернуть параметры провайдера для OCR или классификации без ключа.

        Поле thinking для OCR фиксировано, для классификации берётся
        из настроек. Тайм-ауты не влияют на содержимое ответа; DPI хранится
        отдельно в схеме рендеринга страницы, поэтому этих полей здесь нет.
        Профили кэша из окружения включают модели без ключей: доступность
        транспорта не меняет совместимость уже сохранённого ответа.
        """
        identity = {
            "provider": "deepseek-direct", "base_url": self.base_url,
            "model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
            "thinking": "disabled" if stage == "ocr" else self.classification_thinking,
            "response_format": {"type": "json_object"},
        }
        free = [
            {"provider": provider.name, "base_url": provider.base_url, "model": model,
             **_request_options(provider.name, model, stage),
             **({"image_detail": "high"} if provider.name == "groq" and stage == "ocr" else {}),
             **({"max_completion_tokens": self.groq_max_tokens} if provider.name == "groq" else {})}
            for provider in (self.cache_providers if self.cache_providers is not None else self.free_providers)
            if (model := provider.model_for(stage))
        ]
        if free:
            identity["free_providers"] = free
        return identity


class ProviderError(RuntimeError):
    """Ошибка сети, HTTP или оболочки ответа без автоматического повтора."""


class FreeRouteBlocked(ProviderError):
    """Бесплатность маршрута не подтверждена; inference не отправлен."""


class PaidCallsBlocked(ProviderError):
    """Блокировка платного DeepSeek; бесплатные провайдеры остаются доступны."""


class RateLimitBlocked(ProviderError):
    """Локальная квота исчерпана; HTTP-попытки и ожидания не было."""


class DeepSeekClient:
    """Общий транспорт OCR и классификации с последовательным fallback."""

    def __init__(self, settings, *, session=None, counter=None, rate_limiter=None):
        self.settings = settings
        self.session = session if session is not None else requests.Session()
        if session is None:
            self.session.mount("https://", HTTPAdapter(max_retries=0))
            self.session.mount("https://api.groq.com/", CurlAdapter())
        self.counter = counter if counter is not None else AIRequestCounter()
        self.attempts = []
        self.provider_diagnostics = []
        self._routing_requests = 0
        self.blocked = None
        self._disabled = set()
        self._disabled_models = set()
        self._requesty_catalog = None
        self.metadata_attempts = []
        self._disabled_reasons = {}
        self._cooldown_until = {}
        self._request_lock = Lock()
        self._rate_limiter = rate_limiter if rate_limiter is not None else RequestRateLimiter(settings.rate_limit_path)

    def close(self):
        with self._request_lock:
            self.session.close()

    def request_json(self, messages, *, stage, debug_dir, validate=None, groq_split=None):
        """Вернуть JSON-словарь с provenance фактического провайдера.

        validate проверяет схему этапа до признания ответа успешным. Его
        ValueError/TypeError фиксируются как ошибка попытки и включают fallback.
        Поля происхождения находятся в атрибуте ответа, не в JSON-схеме модели.
        ``groq_split`` -- необязательные части одной OCR-страницы, которые
        использует только Groq; остальные провайдеры получают исходный запрос.
        """
        # Один транспорт/журнал клиента: не допускаем гонок счётчика и сессии,
        # даже если внешний код вызовет клиент из нескольких потоков.
        with self._request_lock:
            return self._request_json(messages, stage=stage, debug_dir=debug_dir,
                                      validate=validate, groq_split=groq_split)

    def _request_json(self, messages, *, stage, debug_dir, validate, groq_split=None):
        if stage not in {"ocr", "classification"}:
            raise ValueError("Неизвестный этап AI")
        if self.settings.no_ai:
            raise ProviderError(
                f"{stage}: AI-запросы запрещены аргументом --no-ai; "
                "совместимый локальный или общий кэш отсутствует либо несовместим"
            )

        # Номер логического запроса не является счётчиком HTTP. Причины
        # отсутствующей конфигурации нужны и для не созданных адаптеров.
        self._routing_requests += 1
        diagnostics = []
        configured = {p.name: p for p in self.settings.free_providers}
        routes = [(configured.get(name, _FreeProvider(name, base_url, "", "", "")), prefix)
                  for name, prefix, base_url in _ACTIVE_FREE_ENDPOINTS
                  if not (stage == "ocr" and name in CLASSIFICATION_ONLY)]
        routes.append((_FreeProvider("deepseek-direct", self.settings.base_url, self.settings.api_key,
                                     self.settings.model, self.settings.model), "DEEPSEEK"))

        def record(candidate, status, kind, reason, attempt=None):
            entry = {
                "request": self._routing_requests, "stage": stage, "provider": candidate.name,
                "model": candidate.model_for(stage) or None,
                "status": status, "kind": kind, "reason": reason,
            }
            if attempt is not None:
                entry["attempt"] = attempt["attempt"]
                if "http_status" in attempt:
                    entry["http_status"] = attempt["http_status"]
            diagnostics.append(entry)
            self.provider_diagnostics.append(entry)

        waited = None
        stop_reason = None
        server_failures = set()
        oversized_requests = set()
        for pass_index in range(2):
            diagnostics = []
            final_error_type = PaidCallsBlocked
            attempts_before = len(self.attempts)
            free_available = 0
            free_cooldown = 0
            cooldown_delays = []
            rate_limit_delays = []
            for index, (candidate, prefix) in enumerate(routes):
                name, model = candidate.name, candidate.model_for(stage)
                paid = name == "deepseek-direct"
                if paid and self.settings.free_only:
                    record(candidate, "SKIPPED", "budget", "Платный fallback запрещён --free-only/AI_FREE_ONLY")
                    continue
                if (name, model) in self._disabled_models:
                    record(candidate, "SKIPPED", "model", "Модель недоступна после HTTP 403/404")
                    continue
                if not candidate.api_key or not model:
                    missing = []
                    if not candidate.api_key:
                        missing.append("CLOUDFLARE_API_TOKEN" if name == "cloudflare" else f"{prefix}_API_KEY")
                    if not model:
                        missing.append("DEEPSEEK_MODEL" if paid else f"{prefix}_{stage.upper()}_MODEL")
                    reason = next((reason for provider, current_stage, reason in self.settings.configuration_issues
                                   if provider == name and current_stage == stage),
                                  "Не заданы: " + ", ".join(missing))
                    record(candidate, "SKIPPED", "configuration", reason)
                    if paid:
                        self.blocked = reason + "; платные запросы не отправлялись"
                    continue
                if (paid and self.blocked) or name in self._disabled:
                    reason = self.blocked if paid else self._disabled_reasons.get(name, "Провайдер отключён")
                    record(candidate, "SKIPPED", "disabled", reason)
                    continue
                if pass_index > 0 and name in server_failures:
                    record(candidate, "SKIPPED", "cooldown",
                           f"{name}: HTTP 5xx в этом запросе; повтор не выполняется")
                    continue
                if pass_index > 0 and name in oversized_requests:
                    record(candidate, "SKIPPED", "budget",
                           f"{name}: запрос превышает допустимый лимит входных токенов; повтор не выполняется")
                    continue
                if not paid:
                    free_available += 1
                remaining = self._cooldown_until.get(name, 0) - time.monotonic()
                if remaining > 0 and not paid:
                    free_cooldown += 1
                    cooldown_delays.append(remaining)
                    if stage == "ocr":
                        final_error_type = RateLimitBlocked
                    record(candidate, "SKIPPED", "cooldown", str(CooldownActive(name, remaining)))
                    continue
                try:
                    if name == "groq" and stage == "classification" and self.settings.groq_tpm is not None:
                        estimated = len(json.dumps(messages, ensure_ascii=False)) / 4
                        if estimated > self.settings.groq_tpm:
                            raise FreeRouteBlocked(f"BLOCKED_BY_TPM: Groq оценка char/4={estimated:.0f} > TPM={self.settings.groq_tpm}; оценка эвристическая")
                    self._check_free_route(candidate, stage)
                    if name == "groq" and stage == "ocr" and groq_split is not None:
                        result = self._request_groq_split(
                            groq_split, stage=stage, debug_dir=debug_dir, provider=name,
                            base_url=candidate.base_url, model=model, api_key=candidate.api_key,
                            validate=validate,
                        )
                    else:
                        result = self._request_once(
                            messages, stage=stage, debug_dir=debug_dir, provider=name,
                            base_url=candidate.base_url, model=model, api_key=candidate.api_key, validate=validate,
                        )
                except FreeRouteBlocked as error:
                    record(candidate, "SKIPPED", "budget", str(error))
                    final_error_type = ProviderError
                except RateLimitBlocked as error:
                    kind = "cooldown" if isinstance(error.__cause__, CooldownActive) else "quota"
                    if not paid and kind == "cooldown":
                        free_cooldown += 1
                        cooldown_delays.append(error.__cause__.retry_after)
                    record(candidate, "SKIPPED", kind, str(error))
                    final_error_type = RateLimitBlocked
                except ProviderError as error:
                    attempt = self.attempts[-1]
                    record(candidate, "FAILED", attempt["error_kind"], str(error), attempt)
                    status_code = attempt.get("http_status")
                    if not paid and status_code == 429:
                        final_error_type = RateLimitBlocked
                        if _request_exceeds_limit(str(error)):
                            oversized_requests.add(name)
                            stop_reason = (f"{name}: запрос превышает допустимый лимит "
                                           "входных токенов; повтор не выполняется")
                        else:
                            delay = self._cooldown_until.get(name, 0) - time.monotonic()
                            if delay > 0:
                                rate_limit_delays.append(delay)
                    elif not paid and isinstance(status_code, int) and status_code >= 500:
                        server_failures.add(name)
                    if paid:
                        final_error_type = type(error)
                except KeyboardInterrupt:
                    record(candidate, "INTERRUPTED", "interrupted", "KeyboardInterrupt", self.attempts[-1])
                    raise
                else:
                    record(candidate, "RECEIVED", "http", "Ответ прошёл проверку", self.attempts[-1])
                    for unused, _ in routes[index + 1:]:
                        record(unused, "SKIPPED", "not_needed", f"Получен валидный ответ {name}; HTTP не требуется")
                    return result
            if stage == "ocr" and pass_index == 0:
                delay = None
                if (len(self.attempts) == attempts_before and free_available > 0
                        and free_cooldown == free_available and cooldown_delays):
                    delay = min(cooldown_delays)
                elif rate_limit_delays:
                    delay = min(rate_limit_delays)
                if delay is not None:
                    if 0 < delay <= 65:
                        time.sleep(delay)
                        waited = delay
                        continue
                    if delay > 65:
                        stop_reason = (f"минимальный cooldown {math.ceil(delay)} с превышает "
                                       "допустимое ожидание 65 с")
            elif stage == "ocr" and pass_index == 1 and waited is not None:
                if (len(self.attempts) == attempts_before and free_available > 0
                        and free_cooldown == free_available):
                    stop_reason = f"после ожидания cooldown {math.ceil(waited)} с провайдеры всё ещё в cooldown"
                elif rate_limit_delays:
                    stop_reason = f"после ожидания {math.ceil(waited)} с временный лимит всё ещё исчерпан"
            break

        details = "; ".join(
            f"{entry['provider']} [{stage}, "
            f"{'HTTP отправлен' if 'attempt' in entry else 'пропущен'}]: {entry['reason']}"
            for entry in diagnostics
        )
        if stop_reason:
            details += f"; {stop_reason}"
        raise final_error_type(f"{stage}: цепочка провайдеров исчерпана; {details}")

    def _check_free_route(self, candidate, stage):
        """Проверить цену Requesty один раз за 5 минут; Cloudflare требует Free plan.

        Запрос каталога не является inference и имеет отдельный журнал.
        Проверка применяется и к программно созданным профилям.
        """
        name, model = candidate.name, candidate.model_for(stage)
        if name in CLASSIFICATION_ONLY and stage != "classification":
            raise FreeRouteBlocked(f"{name}: только классификация")
        if name == "openrouter" and not model.endswith(":free"):
            raise FreeRouteBlocked("OpenRouter: платная модель запрещена")
        if name == "cloudflare" and (
            model not in CLOUDFLARE_MODELS or not self.settings.cloudflare_free_plan_confirmed
            or not re.fullmatch(r"https://api\.cloudflare\.com/client/v4/accounts/[a-fA-F0-9]{32}/ai/v1", candidate.base_url)
        ):
            raise FreeRouteBlocked("Cloudflare: требуется штатный endpoint, разрешённая модель и CLOUDFLARE_FREE_PLAN_CONFIRMED=true (Workers Free)")
        if name != "requesty":
            return
        if model not in REQUESTY_MODELS or candidate.base_url != "https://router.requesty.ai/v1":
            raise FreeRouteBlocked("Requesty: непроверенный маршрут")
        now = time.monotonic()
        if self._requesty_catalog is None or now - self._requesty_catalog[0] >= 300:
            event = {"provider": name, "transport": "requests", "kind": "models", "status": "STARTED"}
            self.metadata_attempts.append(event)
            try:
                response = self.session.get(
                    candidate.base_url + "/models",
                    headers={"Authorization": "Bearer " + candidate.api_key},
                    timeout=(self.settings.connect_timeout, self.settings.read_timeout),
                    allow_redirects=False,
                )
                event["http_status"] = response.status_code
                body = response.json()
                if response.status_code != 200 or not isinstance(body, dict) or not isinstance(body.get("data"), list):
                    raise ValueError("invalid catalog")
                self._requesty_catalog = (now, body["data"])
                event["status"] = "RECEIVED"
            except (requests.RequestException, ValueError):
                event["status"] = "FAILED"
                raise FreeRouteBlocked("Requesty: бесплатность не подтверждена каталогом") from None
        row = next((r for r in self._requesty_catalog[1] if isinstance(r, dict) and r.get("id") == model), {})
        # Каталог Requesty задаёт цены input/output; отсутствие цены не равно 0.
        tiers = row.get("pricing", [])
        if (not all(_zero_price(row.get(k)) for k in ("input_price", "output_price"))
                or not isinstance(tiers, list)
                or any(not isinstance(tier, dict) or not all(_zero_price(tier.get(k))
                           for k in ("input_price", "output_price")) for tier in tiers)):
            raise FreeRouteBlocked("Requesty: каталог не подтвердил нулевые input_price/output_price")

    def _request_groq_split(
        self, split, *, stage, debug_dir, provider, base_url, model, api_key, validate
    ):
        """Отправить части сложной OCR-страницы только через Groq.

        Части и объединение готовит OCR-этап; здесь сохраняются обычные попытки,
        квоты, проверка оболочки ответа и финальная проверка целой страницы.
        """
        fragments = split["fragments"]
        parts = []
        for fragment in fragments[:-1]:
            parts.append(self._request_once(
                fragment["messages"], stage=stage, debug_dir=debug_dir, provider=provider,
                base_url=base_url, model=model, api_key=api_key, validate=fragment.get("validate"),
            ))
        combined = {}
        last = fragments[-1]

        def validate_last(last_data):
            if last.get("validate") is not None:
                last["validate"](last_data)
            merged = split["combine"](parts + [last_data])
            if validate is not None:
                validate(merged)
            combined["data"] = merged

        result = self._request_once(
            last["messages"], stage=stage, debug_dir=debug_dir, provider=provider,
            base_url=base_url, model=model, api_key=api_key, validate=validate_last,
        )
        return ModelResponse(combined["data"], result.provenance)

    def _request_once(
        self, messages, *, stage, debug_dir, provider, base_url, model, api_key, validate
    ):
        if self.settings.no_ai:
            raise ProviderError(f"{stage}: AI-запросы запрещены аргументом --no-ai")
        paid = provider == "deepseek-direct"
        if paid and self.settings.free_only:
            raise PaidCallsBlocked("Платные запросы запрещены --free-only")
        if provider in CLASSIFICATION_ONLY and stage != "classification":
            raise ProviderError(f"{provider}: только классификация")
        token_field = "max_completion_tokens" if provider == "groq" else "max_tokens"
        payload = {
            "model": model,
            "messages": _groq_messages(messages) if provider == "groq" else messages,
            "temperature": 0,
            token_field: (self.settings.groq_max_tokens if provider == "groq"
                          else self.settings.max_tokens),
            "stream": False,
        }
        if provider not in {"nvidia-nim", "requesty"}:
            payload["response_format"] = {"type": "json_object"}
        payload.update(_request_options(provider, model, stage))
        if paid:
            thinking = (
                "disabled" if stage == "ocr" else self.settings.classification_thinking
            )
            payload["thinking"] = {"type": thinking}

        json.dumps(payload, ensure_ascii=False)
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)
        attempt = {
            "attempt": len(self.attempts) + 1,
            "stage": stage,
            "started_at": datetime.now(UTC).isoformat(),
            "provider": provider,
            "transport": "curl" if provider == "groq" else "requests",
            "model": model,
            "status": "STARTED",
            "usage": None,
            "cost": None,
        }
        suffix = f"{attempt['attempt']:03d}_{stage}.json"
        attempt_path = debug_dir / f"attempt_{suffix}"
        limits = next((limit for limit in self.settings.rate_limits if limit.provider == provider), ProviderLimits(provider))
        try:
            with self._rate_limiter.reserve(limits, base_url=base_url, api_key=api_key):
                remaining = self._cooldown_until.get(provider, 0) - time.monotonic()
                if remaining > 0:
                    raise CooldownActive(provider, remaining)
                atomic_json(attempt_path, attempt)
        except (QuotaExceeded, CooldownActive) as error:
            raise RateLimitBlocked(str(error)) from error
        self.attempts.append(attempt)
        setattr(self.counter, stage, getattr(self.counter, stage) + 1)
        started = time.monotonic()

        try:
            response = self.session.post(
                base_url + "/chat/completions",
                headers={"Authorization": "Bearer " + api_key, "Accept": "application/json"},
                json=payload,
                timeout=(self.settings.connect_timeout, self.settings.read_timeout),
                allow_redirects=False,
            )
            status = response.status_code
            attempt["http_status"] = status
            if provider == "groq":
                # Persist only diagnostic headers, never Authorization/cookies.
                attempt["rate_limit_headers"] = {
                    key.lower(): value for key, value in response.headers.items()
                    if key.lower().startswith("x-ratelimit-") or key.lower() == "retry-after"
                }
            if not 200 <= status < 300:
                attempt["error_kind"] = "http"

            if status in {401, 402, 403}:
                if paid:
                    self.blocked = f"DeepSeek HTTP {status}: проверьте ключ, доступ и баланс"
                elif provider == "requesty" and status == 403:
                    self._disabled_models.add((provider, model))
                else:
                    self._disabled.add(provider)
                    self._disabled_reasons[provider] = f"{provider} отключён после HTTP {status}"
            elif status == 404:
                self._disabled_models.add((provider, model))
            elif status in {408, 429} or 500 <= status < 600:
                delay = _retry_delay(response.headers)
                self._rate_limiter.defer(provider, base_url=base_url, api_key=api_key, seconds=delay)
                self._cooldown_until[provider] = time.monotonic() + delay

            try:
                body = response.json()
            except ValueError as error:
                if paid and self.blocked:
                    raise PaidCallsBlocked(self.blocked) from error
                raise ProviderError(f"{provider} HTTP {status}: ответ не JSON") from error

            atomic_json(debug_dir / f"response_{suffix}", _redact(body, api_key))
            if isinstance(body, dict):
                attempt["usage"] = numeric_usage(body.get("usage"))
                usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
                cost = usage.get("cost", body.get("cost"))
                if _nonnegative_number(cost):
                    attempt["cost"] = cost
                if provider == "cloudflare":
                    neurons = usage.get("neurons", body.get("neurons"))
                    if _nonnegative_number(neurons):
                        attempt["neurons"] = neurons
                if body.get("success") is False or body.get("errors"):
                    attempt["error_kind"] = "api"
                    raise ProviderError(f"{provider}: API сообщил ошибку в JSON-ответе")
            if paid and self.blocked:
                raise PaidCallsBlocked(self.blocked)
            if not 200 <= status < 300:
                detail = ""
                if provider == "groq" and isinstance(body, dict) and isinstance(body.get("error"), dict):
                    api_error = {key: _redact(value[:2000], api_key)
                                 for key, value in body["error"].items()
                                 if key in {"message", "type", "code"} and isinstance(value, str)}
                    attempt["api_error"] = api_error
                    detail = ": " + api_error["message"] if api_error.get("message") else ""
                raise ProviderError(f"{provider} HTTP {status}{detail}")

            choices = body.get("choices") if isinstance(body, dict) else None
            if not isinstance(choices, list) or len(choices) != 1:
                raise ProviderError(f"{provider}: нужен один элемент в choices")
            choice = choices[0]
            if not isinstance(choice, dict):
                raise ProviderError(f"{provider}: неверная структура choices")

            reason = choice.get("finish_reason")
            allowed = {
                "stop", "length", "content_filter", "tool_calls",
                "insufficient_system_resource",
            }
            reason = reason if isinstance(reason, str) and reason in allowed else "unknown"
            attempt["finish_reason"] = reason
            if reason != "stop":
                raise ProviderError(f"{provider}: неполный ответ, finish_reason={reason}")

            message = choice.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str) or not content.strip():
                raise ProviderError(f"{provider}: пустой content")
            try:
                # Только целый Markdown JSON-блок Requesty; произвольный текст
                # вокруг объекта и reasoning никогда не разбираются как результат.
                if provider == "requesty":
                    fenced = re.fullmatch(r"\s*```(?:json)?\s*\n(.*?)\n```\s*", content, re.DOTALL)
                    if fenced:
                        content = fenced[1]
                data = json.loads(content)
            except ValueError as error:
                raise ProviderError(f"{provider}: content не является валидным JSON") from error
            if not isinstance(data, dict):
                raise ProviderError(f"{provider}: корень JSON должен быть объектом")

            if validate is not None:
                try:
                    validate(data)
                except (ValueError, TypeError) as error:
                    attempt["error_kind"] = "validation"
                    raise ProviderError(f"{provider}: ответ не прошёл проверку схемы: {_redact(str(error), api_key)}") from error

            attempt["status"] = "RECEIVED"
            return ModelResponse(data, {"provider": provider, "model": model, "base_url": base_url})
        except requests.RequestException as error:
            if isinstance(error, (requests.Timeout, requests.ConnectionError)):
                self._cooldown_until[provider] = time.monotonic() + 60
                self._rate_limiter.defer(provider, base_url=base_url, api_key=api_key, seconds=60)
            attempt["status"] = "FAILED"
            attempt["error_kind"] = "timeout" if isinstance(error, requests.Timeout) else "network"
            attempt["error"] = type(error).__name__
            raise ProviderError(f"{provider}: {type(error).__name__}") from error
        except KeyboardInterrupt:
            attempt["status"] = "INTERRUPTED"
            attempt["error"] = "KeyboardInterrupt"
            raise
        except Exception as error:
            attempt["status"] = "FAILED"
            attempt.setdefault("error_kind", "response")
            attempt["error"] = _redact(str(error), api_key)
            raise
        finally:
            attempt["seconds"] = round(time.monotonic() - started, 3)
            atomic_json(attempt_path, attempt)

def numeric_usage(value):
    """Вернуть известные неотрицательные целые счётчики токенов или None.

    Допускается частичный usage. Неизвестные поля и неверные значения,
    включая bool, отбрасываются; входной словарь не изменяется.
    """
    if not isinstance(value, dict):
        return None
    result = {key: value[key] for key in (
        "prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens",
    ) if type(value.get(key)) is int and value[key] >= 0}
    details = value.get("completion_tokens_details")
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    if type(reasoning) is not int:
        reasoning = value.get("reasoning_tokens")
    if type(reasoning) is int and reasoning >= 0:
        result["reasoning_tokens"] = reasoning
    return result or None


def _nonnegative_number(value):
    return type(value) in {int, float} and math.isfinite(value) and value >= 0


def _zero_price(value):
    try:
        return not isinstance(value, bool) and value is not None and math.isfinite(float(value)) and float(value) == 0
    except (ValueError, TypeError):
        return False


def usage_summary(attempts):
    """Суммировать известные токены и посчитать попытки с неполным usage.

    При неизвестных данных суммы отражают только доступные поля, а
    unknown_usage_attempts показывает неполноту. Неизвестные стоимость и
    счётчики не превращаются в нулевые. Neurons учитываются отдельно от USD.
    """
    known = [u for a in attempts if (u := numeric_usage(a.get("usage"))) is not None]
    result = {
        "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in known),
        "completion_tokens": sum(u.get("completion_tokens", 0) for u in known),
        "total_tokens": sum(u.get("total_tokens", 0) for u in known),
        "unknown_usage_attempts": len(attempts) - sum(
            {"prompt_tokens", "completion_tokens", "total_tokens"}.issubset(u) for u in known
        ),
        "cost": None,
    }
    if attempts:
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if not any(key in u for u in known):
                result[key] = None
    for key in ("reasoning_tokens", "neurons", "cost"):
        values = [a.get(key) if key != "reasoning_tokens" else (a.get("usage") or {}).get(key) for a in attempts]
        known_values = [v for v in values if _nonnegative_number(v)]
        if known_values:
            result[key] = sum(known_values)
            result[f"unknown_{key}_attempts"] = len(values) - len(known_values)
            if key == "cost" and len(known_values) != len(values):
                result["known_cost"] = result["cost"]
                result["cost"] = None
    return result
