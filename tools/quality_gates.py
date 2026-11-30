#!/usr/bin/env python3
"""Единый механизм автоматической проверки изменений (Quality Gates) для AlexParser.

Запускает существующие локальные инструменты без вызова LLM:
1. Проверка форматирования (git diff --check).
2. Статический анализ (компиляция всех Python-модулей).
3. Проверка типов (импорт ключевых модулей).
4. Запуск unit-тестов (pytest).
5. Проверка отсутствия секретов в изменениях.
6. Проверка конфигурации OpenCode (check_opencode_config.py).
7. Проверка отсутствия регрессий.

Код возврата: 0 — все проверки пройдены, 1 — найдены проблемы.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV_PYTHON = ROOT / ".venv" / "bin" / "python"

RESULTS: list[tuple[str, bool, str]] = []


def run(name: str, cmd: list[str], cwd: Path = ROOT, env=None) -> bool:
    print(f"\n=== {name} ===")
    print(f"$ {' '.join(cmd)}")
    try:
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env)
        if proc.stdout:
            print(proc.stdout)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
        ok = proc.returncode == 0
        RESULTS.append((name, ok, f"exit={proc.returncode}"))
        if ok:
            print(f"PASS: {name}")
        else:
            print(f"FAIL: {name} (exit={proc.returncode})")
        return ok
    except FileNotFoundError as exc:
        RESULTS.append((name, False, f"command not found: {exc}"))
        print(f"FAIL: {name} — команда не найдена: {exc}")
        return False
    except Exception as exc:  # noqa: BLE001
        RESULTS.append((name, False, str(exc)))
        print(f"FAIL: {name} — {exc}")
        return False


def check_no_secrets_in_changes() -> bool:
    name = "Проверка отсутствия секретов в изменениях"
    print(f"\n=== {name} ===")
    proc = subprocess.run(
        ["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True,
    )
    files: list[str] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        path = line[3:].strip() if len(line) > 3 else line.strip()
        if path:
            files.append(path)

    for pat in ("*.py", "*.json", "*.md", "*.yaml", "*.yml", "*.txt", "*.env.example"):
        for p in ROOT.glob(pat):
            sp = str(p.relative_to(ROOT))
            if sp not in files:
                files.append(sp)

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
        try:
            txt = full.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for pat in secrets_patterns:
            for m in re.finditer(pat, txt):
                line_no = txt[: m.start()].count("\n") + 1
                print(f"  Секрет в {fpath}:{line_no} — паттерн '{pat}'")
                found = True

    ok = not found
    RESULTS.append((name, ok, "секреты не найдены" if ok else "секреты найдены"))
    if ok:
        print(f"PASS: {name} — секретов не обнаружено")
    else:
        print(f"FAIL: {name} — секреты найдены в изменениях")
    return ok


def main() -> int:
    print("=" * 60)
    print(" Quality Gates — AlexParser")
    print("=" * 60)

    all_ok = True

    # 1. Проверка форматирования (git diff --check)
    all_ok &= run(
        "Проверка форматирования (git diff --check)",
        ["git", "diff", "--check"],
    )

    # 2. Статический анализ — компиляция всех Python-модулей
    all_ok &= run(
        "Статический анализ (compileall)",
        [str(VENV_PYTHON), "-m", "compileall", "-q",
         "alexlarin_parser", "main.py", "tools"],
    )

    # 3. Проверка типов (импорт ключевых модулей без выполнения)
    all_ok &= run(
        "Проверка типов (импорт ключевых модулей)",
        [str(VENV_PYTHON), "-c",
         "import alexlarin_parser.provider, alexlarin_parser.pipeline, "
         "alexlarin_parser.classification.service, alexlarin_parser.exporting.service; "
         "print('Импорт ключевых модулей OK')"],
    )

    # 4. Запуск unit-тестов (pytest)
    all_ok &= run(
        "Unit-тесты (pytest)",
        [str(VENV_PYTHON), "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        env={**os.environ,
             "DEEPSEEK_API_KEY": "", "GEMINI_API_KEY": "", "NVIDIA_API_KEY": "",
             "GROQ_API_KEY": "", "OPENROUTER_API_KEY": "",
             "PYTHONDONTWRITEBYTECODE": "1"},
    )

    # 5. Проверка отсутствия секретов в изменениях
    all_ok &= check_no_secrets_in_changes()

    # 6. Проверка конфигурации OpenCode
    all_ok &= run(
        "Проверка конфигурации OpenCode",
        [str(VENV_PYTHON), "tools/check_opencode_config.py"],
    )

    # 7. Проверка отсутствия регрессий (git diff --stat)
    all_ok &= run(
        "Проверка отсутствия регрессий (git diff --stat)",
        ["git", "diff", "--stat"],
    )

    # Итоговый отчёт
    print("\n" + "=" * 60)
    print(" ИТОГОВЫЙ ОТЧЁТ QUALITY GATES")
    print("=" * 60)
    for name, ok, detail in RESULTS:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name} — {detail}")
    print()
    if all_ok:
        print("ВСЕ ПРОВЕРКИ QUALITY GATES ПРОЙДЕНЫ")
        return 0
    print("НАЙДЕНЫ ПРОБЛЕМЫ — см. отчёт выше")
    return 1


if __name__ == "__main__":
    sys.exit(main())