"""Ручное управление конвейером alexlarin_parser."""

import subprocess
import sys
from pathlib import Path

from alexlarin_parser import control_reports

ROOT = Path(__file__).resolve().parent
MAX_VARIANTS = 10


def run_parser(*args: str) -> int:
    """Запускает существующий CLI парсера."""

    command = [
        sys.executable,
        "-u",
        str(ROOT / "main.py"),
        *args,
    ]

    result = subprocess.run(
        command,
        cwd=ROOT,
        check=False,
    )

    statuses = {
        0: "SUCCESS",
        1: "FAILED",
        2: "NEEDS_REVIEW",
        130: "INTERRUPTED",
    }

    print(
        "\nРезультат:",
        statuses.get(result.returncode, f"Код {result.returncode}"),
    )

    return result.returncode


def _read_int(prompt: str) -> int | None:
    """Прочитать целое число или вернуть None при пустом/неверном вводе."""

    raw = input(prompt).strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        print("Ошибка: ожидается целое число")
        return None


def get_range() -> tuple[int, int]:
    """Запрашивает диапазон из 1–10 вариантов."""

    start = _read_int("Начальный вариант: ")
    if start is None:
        raise ValueError("Начальный вариант не указан")
    end = _read_int("Конечный вариант: ")
    if end is None:
        raise ValueError("Конечный вариант не указан")

    if not 1 <= start <= end <= 557:
        raise ValueError("Допустимы варианты от 1 до 557")

    if end - start + 1 > MAX_VARIANTS:
        raise ValueError(f"За один запуск допускается не более {MAX_VARIANTS} вариантов")

    return start, end


def process_next_variants() -> int | None:
    """Показать локальный выбор и запустить CLI только после явного согласия."""
    selected = control_reports.next_variants(ROOT, limit=MAX_VARIANTS)
    control_reports.show_variants(selected)
    if not selected:
        return None
    print(f"Выбрано вариантов: {len(selected)} (максимум {MAX_VARIANTS}).")
    print("Возможны AI-запросы, включая платный DeepSeek.")
    confirmation = input("Начать обработку? Введите да/yes: ").strip().lower()
    if confirmation not in {"да", "yes"}:
        print("Обработка отменена")
        return None
    selection = ",".join(str(row["number"]) for row in selected)
    return run_parser("--batch", selection, "--max-variants", str(len(selected)))


MENU = """
==================================================
            ALEXLARIN PARSER CONTROL
==================================================

ОБРАБОТКА
 1. Обработать один вариант
 2. Обработать диапазон вариантов
 3. Проверить план
 4. Пересобрать локально без AI-запросов
 5. Возобновить прерванный запуск

ОТЧЁТНОСТЬ
 6. Показать последний отчёт
 7. Показать статистику AI-провайдеров
 8. Показать варианты NEEDS_REVIEW
 9. Показать варианты SUCCESS
10. Показать общий прогресс

АВТОМАТИЗАЦИЯ
11. Найти следующие 10 необработанных вариантов
12. Обработать следующие 10 необработанных вариантов
13. Проверить AI-модель (один бесплатный запрос)

 0. Выход
==================================================
"""


def main() -> None:
    """Показывает меню управления."""

    while True:
        try:
            print(MENU)

            choice = input("\nВыберите действие: ").strip()

            if not choice:
                continue

            if choice == "0":
                break

            if choice in {"1", "2", "3", "4"}:
                try:
                    if choice == "1":
                        number = _read_int("Номер варианта: ")
                        if number is None:
                            print("Ошибка: номер варианта не указан")
                            continue
                        start = end = number
                        if not 1 <= number <= 557:
                            raise ValueError("Номер должен быть от 1 до 557")
                    else:
                        start, end = get_range()
                except ValueError as error:
                    print(f"Ошибка: {error}")
                    continue

                args = [
                    "--batch",
                    f"{start}-{end}",
                    "--max-variants",
                    str(end - start + 1),
                ]

                if choice == "3":
                    args.append("--plan")

                elif choice == "4":
                    args.extend(["--local-only", "--no-ai"])

                run_parser(*args)


            elif choice == "5":
                manifest = input("Путь к manifest.json: ").strip()

                if not manifest:
                    print("Ошибка: путь к манифесту не указан")
                    continue

                manifest_path = Path(manifest)
                if not manifest_path.is_file():
                    print("Файл манифеста не найден")
                    continue

                run_parser("--resume", str(manifest_path), "--max-variants", str(MAX_VARIANTS))

            elif choice == "13":
                from alexlarin_parser.provider_diagnostics import (
                    check_model,
                    show_check,
                )
                name = input("Провайдер (gemini/nvidia-nim/groq/openrouter/requesty/cloudflare): ").strip()
                if name not in {"gemini", "nvidia-nim", "groq", "openrouter", "requesty", "cloudflare"}:
                    print("Неизвестный бесплатный провайдер")
                    continue
                stage = input("Этап (ocr/classification, Enter = classification): ").strip() or "classification"
                try:
                    show_check(check_model(ROOT, name, stage))
                except (OSError, ValueError) as error:
                    print(f"Проверка недоступна: {error}")

            elif choice in {"6", "7", "8", "9", "10", "11", "12"}:
                try:
                    if choice == "6":
                        control_reports.show_latest(ROOT)
                    elif choice == "7":
                        control_reports.show_providers(ROOT)
                    elif choice in {"8", "9", "10"}:
                        status = {"8": "NEEDS_REVIEW", "9": "SUCCESS"}.get(choice)
                        control_reports.show_progress(ROOT, status=status)
                    elif choice == "11":
                        control_reports.show_variants(
                            control_reports.next_variants(ROOT, limit=MAX_VARIANTS)
                        )
                    else:
                        process_next_variants()
                except (OSError, ValueError) as error:
                    print(f"Локальные данные недоступны: {error}")

            else:
                print("Неизвестная команда")

        except (KeyboardInterrupt, EOFError):
            print("\nПрервано пользователем")
            break


if __name__ == "__main__":
    main()
