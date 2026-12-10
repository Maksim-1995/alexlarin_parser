"""Один бесплатный диагностический вызов production-профиля без fallback."""

import argparse
from pathlib import Path

from alexlarin_parser.provider_diagnostics import check_model, show_check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "provider",
        choices=[
            "gemini",
            "nvidia",
            "nvidia-nim",
            "groq-ocr",
            "groq-classification",
            "openrouter-ocr",
            "openrouter-classification",
            "requesty",
            "cloudflare",
        ],
    )
    args = parser.parse_args()
    name = args.provider
    stage = "classification"
    if name.endswith(("-ocr", "-classification")):
        name, stage = name.rsplit("-", 1)
    if name == "nvidia":
        name = "nvidia-nim"
    show_check(check_model(Path(__file__).resolve().parent, name, stage))


if __name__ == "__main__":
    main()
