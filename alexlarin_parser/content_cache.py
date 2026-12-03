"""Кэш проверенных ответов по входу модели, без идентификаторов варианта."""

from pathlib import Path

from .io import atomic_json, fingerprint, read_json
from .model_response import ModelResponse


def response_cache_path(context, stage, identity, *, cache_dir=None):
    """Обычные запуски делят кэш; явный cache_dir изолирует fresh/resume.

    В файле нет запроса, base64 или ключей. identity содержит только хеш
    сообщений и публичные настройки совместимости, подготовленные этапом.
    """
    root = (Path(cache_dir) / "by_content" if cache_dir is not None else
            Path(context.base_dir) / "input" / "cache" / "model_responses")
    return root / stage / f"{fingerprint(identity)}.json"


def compatible_identity(saved, current):
    """Старый маршрут может быть подмножеством профилей без API-ключей.

    Все сохранённые модели и параметры должны совпасть. Остальные поля
    identity сравниваются точно; неизвестные/изменённые профили отклоняются.
    """
    if not isinstance(saved, dict) or not isinstance(current, dict):
        return saved == current
    if saved.keys() != current.keys():
        # Только список маршрута мог отсутствовать у прямого протокола.
        if saved.keys() - {"free_providers"} != current.keys() - {"free_providers"}:
            return False
    for key in saved.keys() | current.keys():
        if key == "free_providers":
            previous, profiles = saved.get(key, []), current.get(key, [])
            if not isinstance(previous, list) or not isinstance(profiles, list):
                return False
            if any(profile not in profiles for profile in previous):
                return False
        elif key in {"provider", "provider_settings"}:
            if not compatible_identity(saved.get(key), current.get(key)):
                return False
        elif saved.get(key) != current.get(key):
            return False
    return True


def _read_response(path, identity, validate):
    """Проверить identity, целостность ответа и схему до использования кэша."""
    cached = read_json(path)
    try:
        if not isinstance(cached, dict) or not compatible_identity(cached.get("identity"), identity):
            return None
        response = cached["response"]
        if cached.get("response_sha256") != fingerprint(response):
            return None
        if "record_sha256" in cached and cached["record_sha256"] != fingerprint({
            "response": response, "provenance": cached.get("provenance"),
        }):
            return None
        validate(response)
        return ModelResponse(response, cached.get("provenance"))
    except (KeyError, TypeError, ValueError):
        return None


def write_response(path, identity, response):
    """Записать ответ атомарно; вызывающий этап уже обязан проверить схему."""
    record = {"response": response, "provenance": getattr(response, "provenance", None)}
    atomic_json(path, {"identity": identity, "response_sha256": fingerprint(response),
                       "record_sha256": fingerprint(record), **record})


def read_response(path, identity, validate):
    """Искать точный ключ, затем совместимый старый ключ без переписи кэшей."""
    response = _read_response(path, identity, validate)
    if response is not None:
        return response
    # Старые ключи хешировали только провайдеров с доступными ключами.
    # Проверяем полную identity и контрольные суммы каждой записи.
    for candidate in sorted(Path(path).parent.glob("*.json")):
        if candidate != path:
            response = _read_response(candidate, identity, validate)
            if response is not None:
                return response
    return None
