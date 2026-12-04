"""Ручная проверка доступности AI-моделей. временный скрипт, который проверяет доступность моделей и их способность отвечать на тестовый запрос."""

import argparse
import json
import os
import time
from pathlib import Path

import requests


def load_config() -> dict:
    config = {}

    for line in Path(".env").read_text().splitlines():
        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        config[key.strip()] = value.strip().strip("\"'")

    config.update(os.environ)
    return config


CONFIG = load_config()

PROMPT = (
    "Определи тему задачи: решите уравнение x² - 5x + 6 = 0. "
    'Верни только JSON в формате {"topic": "название темы"}.'
)


MODELS = {
    "gemini": (
        "GEMINI_API_KEY",
        "https://generativelanguage.googleapis.com/v1beta/models/",
        CONFIG.get("GEMINI_CLASSIFICATION_MODEL", "gemini-3.5-flash"),
    ),
    "nvidia": (
        "NVIDIA_API_KEY",
        "https://integrate.api.nvidia.com/v1/chat/completions",
        CONFIG.get(
            "NVIDIA_CLASSIFICATION_MODEL",
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
        ),
    ),
    "groq-ocr": (
        "GROQ_API_KEY",
        "https://api.groq.com/openai/v1/chat/completions",
        CONFIG.get("GROQ_OCR_MODEL", "qwen/qwen3.8-27b"),
    ),
    "groq-classification": (
        "GROQ_API_KEY",
        "https://api.groq.com/openai/v1/chat/completions",
        CONFIG.get("GROQ_CLASSIFICATION_MODEL", "openai/gpt-oss-120b"),
    ),
    "openrouter-ocr": (
        "OPENROUTER_API_KEY",
        "https://openrouter.ai/api/v1/chat/completions",
        CONFIG.get(
            "OPENROUTER_OCR_MODEL",
            "nvidia/nemotron-3.5-super-vl:free",
        ),
    ),
    "openrouter-classification": (
        "OPENROUTER_API_KEY",
        "https://openrouter.ai/api/v1/chat/completions",
        CONFIG.get(
            "OPENROUTER_CLASSIFICATION_MODEL",
            "particle-ai/particle-1:free",
        ),
    ),
}


def check_model(provider: str) -> None:
    key_name, url, model = MODELS[provider]
    api_key = CONFIG.get(key_name, "")

    if provider.startswith("openrouter") and not api_key:
        api_key = CONFIG.get("OPEN_ROUTER_API_KEY", "")

    print("\n" + "=" * 60)
    print(f"Provider: {provider}")
    print(f"Model: {model}")
    print(f"API key: {'PRESENT' if api_key else 'MISSING'}")

    if not api_key:
        print("STATUS: NOT_CONFIGURED")
        return

    if not model:
        print("STATUS: MODEL_NOT_CONFIGURED")
        return

    if provider.startswith("openrouter") and not model.endswith(":free"):
        print("STATUS: SKIPPED — модель не имеет суффикса :free")
        return

    if provider == "gemini":
        url = f"{url}{model}:generateContent"

        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }

        payload = {
            "contents": [
                {
                    "parts": [{"text": PROMPT}],
                }
            ],
            "generationConfig": {
                "maxOutputTokens": 512,
                "responseMimeType": "application/json",
            },
        }

    else:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": PROMPT,
                }
            ],
            "max_tokens": 512,
            "stream": False,
        }

        if provider == "nvidia":
            payload["reasoning_effort"] = "none"
            payload["response_format"] = {"type": "json_object"}

        elif provider == "groq-classification":
            payload["reasoning_effort"] = "low"

        elif provider == "groq-ocr":
            payload["reasoning_effort"] = "none"

        elif provider == "openrouter-ocr":
            payload["reasoning"] = {"effort": "none"}

    started = time.monotonic()

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=(10, 90),
            allow_redirects=False,
        )

        elapsed = time.monotonic() - started

        print(f"HTTP: {response.status_code}")
        print(f"Time: {elapsed:.2f} sec")

        for name, value in response.headers.items():
            if name.lower().startswith("x-ratelimit") or (
                name.lower() == "retry-after"
            ):
                print(f"{name}: {value}")

        try:
            data = response.json()
        except ValueError:
            print("STATUS: INVALID_JSON_RESPONSE")
            print(response.text[:500].replace(api_key, "[REDACTED]"))
            return

        if response.status_code != 200:
            print("STATUS: FAILED")
            error = json.dumps(data, ensure_ascii=False, indent=2)
            print(error.replace(api_key, "[REDACTED]"))
            return

        if provider == "gemini":
            candidate = data["candidates"][0]

            content = "".join(
                part.get("text", "")
                for part in candidate.get("content", {}).get("parts", [])
                if not part.get("thought")
            )

            finish_reason = candidate.get("finishReason")
            usage = data.get("usageMetadata")

        else:
            choice = data["choices"][0]
            content = choice.get("message", {}).get("content") or ""
            finish_reason = choice.get("finish_reason")
            usage = data.get("usage")

        print(f"Finish reason: {finish_reason}")
        print(f"Answer: {content}")
        print(f"Usage: {json.dumps(usage, ensure_ascii=False)}")

        if not content.strip():
            print("STATUS: EMPTY_RESPONSE")
            return

        if finish_reason not in {"stop", "STOP"}:
            print("STATUS: INCOMPLETE_RESPONSE")
            return

        try:
            result = json.loads(content)

            if isinstance(result, dict) and result.get("topic"):
                print("STATUS: SUCCESS")
            else:
                print("STATUS: INVALID_TEST_SCHEMA")

        except json.JSONDecodeError:
            print("STATUS: MODEL_RESPONDED_BUT_INVALID_JSON")

    except requests.exceptions.Timeout:
        print("STATUS: TIMEOUT")

    except requests.exceptions.ConnectionError:
        print("STATUS: CONNECTION_ERROR")

    except (KeyError, IndexError, TypeError):
        print("STATUS: UNEXPECTED_RESPONSE_STRUCTURE")

    except requests.exceptions.RequestException as error:
        print(f"STATUS: {type(error).__name__}")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "provider",
        choices=list(MODELS),
    )

    args = parser.parse_args()
    check_model(args.provider)


if __name__ == "__main__":
    main()