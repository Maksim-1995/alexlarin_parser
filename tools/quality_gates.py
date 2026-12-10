#!/usr/bin/env python3
"""Единый механизм автоматической проверки изменений (Quality Gates) для AlexParser.

Локальные проверки без LLM, включая pytest и критический Ruff.
Некритические замечания Ruff имеют статус WARN и не блокируют результат.
Проверка секретов базовая эвристическая и не гарантирует их отсутствия.

Код возврата: 0 — обязательные проверки пройдены, 1 — найдены проблемы.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable

RESULTS: list[tuple[str, str, str]] = []


def run(name: str, cmd: list[str], cwd: Path = ROOT, env=None, *, informational: bool = False) -> bool:
    print(f"\n=== {name} ===")
    print(f"$ {' '.join(cmd)}")
    try:
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env)
        if proc.stdout:
            print(proc.stdout)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
        status = "PASS" if proc.returncode == 0 else "FAIL"
        # Ruff: 1 — замечания, 2 (и другие коды) — сбой инструмента.
        if (informational and proc.returncode == 1
                and "No module named ruff" not in (proc.stderr or "")):
            status = "WARN"
        RESULTS.append((name, status, f"exit={proc.returncode}"))
        print(f"{status}: {name} (exit={proc.returncode})")
        return status != "FAIL"
    except FileNotFoundError as exc:
        RESULTS.append((name, "FAIL", f"command not found: {exc}"))
        print(f"FAIL: {name} — команда не найдена: {exc}")
        return False
    except Exception as exc:  # noqa: BLE001
        RESULTS.append((name, "FAIL", str(exc)))
        print(f"FAIL: {name} — {exc}")
        return False


def check_no_secrets_in_changes() -> bool:
    name = "Базовая эвристическая проверка секретов"
    print(f"\n=== {name} ===")
    try:
        # NUL сохраняет пробелы, Unicode и переводы строк в именах.
        proc = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard",
             "--deduplicate", "-z"],
            cwd=ROOT, capture_output=True, check=True,
        )
        eligible = {os.fsdecode(path) for path in proc.stdout.split(b"\0") if path}
        files = set()
        for args in (
            ["git", "diff", "--name-only", "-z"],
            ["git", "diff", "--cached", "--name-only", "-z"],
            ["git", "ls-files", "--others", "--exclude-standard", "-z"],
        ):
            changed = subprocess.run(args, cwd=ROOT, capture_output=True, check=True)
            files.update(os.fsdecode(path) for path in changed.stdout.split(b"\0") if path)
        # Сохраняем прежний охват: изменения и текстовые файлы корня.
        for pat in ("*.py", "*.json", "*.md", "*.yaml", "*.yml", "*.txt", "*.env.example"):
            files.update(str(path.relative_to(ROOT)) for path in ROOT.glob(pat))
        files = sorted(files & eligible)
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = f"не удалось получить список файлов Git ({type(exc).__name__})"
        RESULTS.append((name, "FAIL", detail))
        print(f"FAIL: {name} — {detail}")
        return False

    import re
    secrets_patterns = [
        r"API_KEY\s*=\s*['\"][^'\"]+['\"]",
        r"SECRET\s*=\s*['\"][^'\"]+['\"]",
        r"PASSWORD\s*=\s*['\"][^'\"]+['\"]",
        r"TOKEN\s*=\s*['\"][^'\"]+['\"]",
        r"sk-[A-Za-z0-9]{20,}",
        r"Authorization:\s*Bearer",
    ]

    found = False
    for fpath in files:
        full = ROOT / fpath
        if not full.is_file() or full.is_symlink():
            continue
        if ".venv" in full.parts or "__pycache__" in full.parts:
            continue
        if full.name == ".env" or (
            full.name.startswith(".env.") and full.name != ".env.example"
        ):
            continue
        try:
            txt = full.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            print(f"  Не удалось прочитать файл {fpath!r}")
            found = True
            continue
        for pat in secrets_patterns:
            for m in re.finditer(pat, txt):
                line_no = txt[: m.start()].count("\n") + 1
                print(f"  Секрет в {fpath!r}:{line_no} — паттерн '{pat}'")
                found = True

    ok = not found
    RESULTS.append((name, "PASS" if ok else "FAIL", "секреты не найдены" if ok else "секреты найдены"))
    if ok:
        print(f"PASS: {name} — секретов не обнаружено")
    else:
        print(f"FAIL: {name} — секреты найдены в изменениях")
    return ok


def main() -> int:
    print("=" * 60)
    print(" Quality Gates — AlexParser")
    print("=" * 60)

    RESULTS.clear()
    all_ok = True

    # 1. Проверка Git diff
    all_ok &= run(
        "Проверка Git diff",
        ["git", "diff", "--check"],
    )

    all_ok &= run("Проверка Git diff (staged)", ["git", "diff", "--cached", "--check"])

    targets = ["alexlarin_parser", "main.py", "tools", "tests"]
    all_ok &= run(
        "Ruff: критические ошибки",
        [PYTHON, "-m", "ruff", "check", "--isolated", "--select", "E9,F63,F7,F82", *targets],
    )
    all_ok &= run(
        "Ruff: статистика замечаний",
        [PYTHON, "-m", "ruff", "check", *targets, "--statistics"],
        informational=True,
    )
    all_ok &= run(
        "Ruff: форматирование",
        [PYTHON, "-m", "ruff", "format", "--check", *targets],
        informational=True,
    )

    # 2. Проверка компиляции — компиляция всех Python-модулей
    all_ok &= run(
        "Проверка компиляции Python",
        [PYTHON, "-m", "compileall", "-q",
         "alexlarin_parser", "main.py", "tools"],
    )

    # 3. Импорт ключевых модулей
    all_ok &= run(
        "Import Smoke Test",
        [PYTHON, "-c",
         "import alexlarin_parser.provider, alexlarin_parser.pipeline, "
         "alexlarin_parser.classification.service, alexlarin_parser.exporting.service; "
         "print('Импорт ключевых модулей OK')"],
    )

    # 4. Запуск unit-тестов (pytest)
    all_ok &= run(
        "Регрессионные тесты (pytest)",
        [PYTHON, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        env={**os.environ,
             "DEEPSEEK_API_KEY": "", "GEMINI_API_KEY": "", "NVIDIA_API_KEY": "",
             "GROQ_API_KEY": "", "OPENROUTER_API_KEY": "", "OPEN_ROUTER_API_KEY": "",
             "REQUESTY_API_KEY": "", "CLOUDFLARE_API_TOKEN": "",
             "PYTHONDONTWRITEBYTECODE": "1"},
    )

    # 5. Проверка отсутствия секретов в изменениях
    all_ok &= check_no_secrets_in_changes()

    # 6. Проверка конфигурации OpenCode
    all_ok &= run(
        "Проверка конфигурации OpenCode",
        [PYTHON, "tools/check_opencode_config.py"],
    )

    # Итоговый отчёт
    print("\n" + "=" * 60)
    print(" ИТОГОВЫЙ ОТЧЁТ QUALITY GATES")
    print("=" * 60)
    for name, status, detail in RESULTS:
        print(f"  [{status}] {name} — {detail}")
    print()
    if all_ok:
        print("ВСЕ ПРОВЕРКИ QUALITY GATES ПРОЙДЕНЫ")
        return 0
    print("НАЙДЕНЫ ПРОБЛЕМЫ — см. отчёт выше")
    return 1


if __name__ == "__main__":
    sys.exit(main())
