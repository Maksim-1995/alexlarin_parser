"""Ограниченная ручная проверка production-профилей без fallback и DeepSeek."""

from dataclasses import replace
from datetime import UTC
from pathlib import Path

from .provider import DeepSeekClient, DeepSeekSettings, ProviderError

PROMPT = (
    "Определи тему задачи: решите уравнение x² - 5x + 6 = 0. "
    'Верни только JSON в формате {"topic": "название темы"}.'
)


def check_model(base_dir, provider, stage="classification", *, session=None):
    """Один короткий запрос выбранного этапа с реальным payload/transport.

    OCR-профиль проверяется текстом: такая проверка не доказывает vision/OCR.
    Модели, параметры, тайм-ауты и квоты берутся из production-конфигурации.
    """
    if provider == "deepseek-direct":
        raise ValueError("Платные диагностические вызовы запрещены")
    if stage not in {"ocr", "classification"}:
        raise ValueError("Неизвестный этап")
    settings = DeepSeekSettings.from_env(base_dir, free_only=True)
    selected = tuple(
        p for p in settings.free_providers if p.name == provider and p.model_for(stage)
    )
    report = {
        "provider": provider,
        "stage": stage,
        "model": selected[0].model_for(stage) if selected else None,
        "api_key": "PRESENT" if selected else "MISSING/INACTIVE",
        "status": "NOT_CONFIGURED",
        "transport": "curl" if provider == "groq" else "requests",
        "json_valid": None,
    }
    if not selected:
        return report
    settings = replace(settings, api_key="", free_providers=selected)
    client = DeepSeekClient(settings, session=session)
    try:

        def validate(data):
            if not isinstance(data.get("topic"), str) or not data["topic"].strip():
                raise ValueError("Нужно непустое поле topic")

        client.request_json(
            [{"role": "user", "content": PROMPT}],
            stage=stage,
            debug_dir=Path(base_dir) / "reports" / "model_checks" / _run_id(),
            validate=validate,
        )
        report.update(status="SUCCESS", json_valid=True)
    except ProviderError as error:
        report.update(status="FAILED", error=str(error))
    finally:
        if client.attempts:
            report.update(client.attempts[-1])
            report["status"] = (
                "SUCCESS" if client.attempts[-1]["status"] == "RECEIVED" else "FAILED"
            )
        report["metadata_attempts"] = client.metadata_attempts
        report["diagnostics"] = client.provider_diagnostics
        client.close()
    return report


def _run_id():
    import uuid
    from datetime import datetime

    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]


def show_check(report):
    usage = report.get("usage") or {}
    fields = [
        ("Provider", report["provider"]),
        ("Model", report.get("model")),
        ("Stage", report["stage"]),
        ("Transport", report["transport"]),
        ("API key", report["api_key"]),
        ("HTTP", report.get("http_status")),
        ("Latency", report.get("seconds")),
        ("Finish reason", report.get("finish_reason")),
        ("JSON", report.get("json_valid")),
        ("Input tokens", usage.get("prompt_tokens")),
        ("Output tokens", usage.get("completion_tokens")),
        ("Reasoning tokens", usage.get("reasoning_tokens")),
        ("Total tokens", usage.get("total_tokens")),
        ("Neurons", report.get("neurons")),
        ("Cost", report.get("cost")),
        ("Status", report["status"]),
        ("Error", report.get("error")),
    ]
    for label, value in fields:
        print(f"{label}: {value if value is not None else 'UNKNOWN'}")
