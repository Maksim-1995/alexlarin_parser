"""Ручное управление конвейером alexlarin_parser."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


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
    """Запрашивает диапазон из 1–5 вариантов."""

    start = _read_int("Начальный вариант: ")
    if start is None:
        raise ValueError("Начальный вариант не указан")
    end = _read_int("Конечный вариант: ")
    if end is None:
        raise ValueError("Конечный вариант не указан")

    if not 1 <= start <= end <= 551:
        raise ValueError("Допустимы варианты от 1 до 551")

    if end - start + 1 > 5:
        raise ValueError("За один запуск допускается не более 5 вариантов")

    return start, end


def main() -> None:
    """Показывает меню управления."""

    while True:
        try:
            print(
                "\n1. Обработать один вариант"
                "\n2. Обработать диапазон"
                "\n3. Проверить план"
                "\n4. Пересобрать локально без AI-запросов"
                "\n5. Возобновить прерванный запуск"
                "\n0. Выход"
            )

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
                        if not 1 <= number <= 551:
                            raise ValueError("Номер должен быть от 1 до 551")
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

                run_parser("--resume", str(manifest_path))

            else:
                print("Неизвестная команда")

        except (KeyboardInterrupt, EOFError):
            print("\nПрервано пользователем")
            break


if __name__ == "__main__":
    main()
