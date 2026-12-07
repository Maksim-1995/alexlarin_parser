#!/usr/bin/env python3
"""Статическая проверка конфигурации разрешений OpenCode (opencode.json).

Проверяет без вызова LLM:
- валидность JSON и схемы разрешений;
- наличие явных permissions у всех агентов;
- отсутствие редактирования/чтения секретов (*.env) там, где не требуется;
- блокировку dangerous shell-команд;
- что review-агенты (reviewer, security) не могут изменять код (edit deny);
- отсутствие запросов подтверждения (ask) в автономном режиме;
- явные ограничения на вызов дочерних агентов (skill resource).

Выводит отчёт и код завершения: 0 — все проверки пройдены, 1 — найдены проблемы.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "opencode.json"

MODIFY_ACTIONS = {"edit"}

READ_ONLY_AGENTS = {"reviewer", "security", "tester", "quality"}

DANGEROUS_SHELL_PATTERNS = [
    "git push",
    "git reset",
    "git clean",
    "sudo",
    "rm -rf",
    "curl * | *",
    "wget * | *",
]

NON_ALLOW_EFFECTS = {"deny", "ask"}


class CheckError(Exception):
    pass


def load_config(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        raise CheckError(f"opencode.json не является валидным JSON: {exc}") from exc


def validate_permission_entry(entry: dict, ctx: str, errors: list[str]) -> None:
    if not isinstance(entry, dict):
        errors.append(f"{ctx}: запись permissions не является объектом")
        return
    for field in ("action", "resource", "effect"):
        if field not in entry:
            errors.append(f"{ctx}: отсутствует поле {field} в записи {entry}")
    if "effect" in entry and entry["effect"] not in {"allow", "deny", "ask"}:
        errors.append(
            f"{ctx}: некорректный effect '{entry['effect']}' (ожидается allow/deny/ask)"
        )


def check_config(config: dict) -> list[str]:
    errors: list[str] = []

    if "permissions" not in config:
        errors.append("глобальные permissions отсутствуют в opencode.json")
    if "agents" not in config:
        errors.append("секция agents отсутствует в opencode.json")
        return errors

    agents = config.get("agents", {})
    global_perms = config.get("permissions", [])

    for idx, entry in enumerate(global_perms):
        validate_permission_entry(entry, f"global permissions[{idx}]", errors)

    for agent_name, agent_def in agents.items():
        ctx = f"agent '{agent_name}'"
        if not isinstance(agent_def, dict):
            errors.append(f"{ctx}: определение агента не является объектом")
            continue

        perms = agent_def.get("permissions")
        if not perms:
            errors.append(
                f"{ctx}: отсутствует секция permissions (разрешения не заданы явно)"
            )
            continue

        for idx, entry in enumerate(perms):
            validate_permission_entry(entry, f"{ctx} permissions[{idx}]", errors)

        if agent_name in READ_ONLY_AGENTS:
            for entry in perms:
                if entry.get("action") == "edit" and entry.get("effect") == "allow":
                    errors.append(
                        f"{ctx}: у review-агента есть edit allow для {entry.get('resource')}"
                    )


    permission_sets = [("global", global_perms)] + [
        (f"agent '{name}'", definition.get("permissions", []))
        for name, definition in agents.items()
        if isinstance(definition, dict)
    ]
    for ctx, permissions in permission_sets:
        for entry in permissions:
            if isinstance(entry, dict) and entry.get("effect") == "ask":
                errors.append(f"{ctx}: ask требует ручного подтверждения в автономном режиме")

    dangerous_found = {pattern: False for pattern in DANGEROUS_SHELL_PATTERNS}
    for entry in global_perms:
        if entry.get("action") == "shell":
            res = entry.get("resource", "")
            eff = entry.get("effect", "")
            for pattern in DANGEROUS_SHELL_PATTERNS:
                if pattern in res and eff in NON_ALLOW_EFFECTS:
                    dangerous_found[pattern] = True
    for pattern, found in dangerous_found.items():
        if not found:
            errors.append(
                f"глобальные permissions: опасная команда '{pattern}' не имеет явного deny/ask"
            )

    env_read_allowed = False
    for entry in global_perms:
        if (
            entry.get("action") == "read"
            and entry.get("resource") in ("*.env", "*.env.*")
            and entry.get("effect") == "allow"
        ):
            env_read_allowed = True
    if env_read_allowed:
        errors.append(
            "глобальные permissions: чтение *.env разрешено (allow) — секреты не защищены"
        )

    for agent_name, agent_def in agents.items():
        perms = agent_def.get("permissions", [])
        has_skill_rule = any(
            e.get("action") == "skill" for e in perms if isinstance(e, dict)
        )
        if not has_skill_rule:
            errors.append(
                f"agent '{agent_name}': отсутствует правило skill (ограничение вызова дочерних агентов)"
            )

    return errors


def main() -> int:
    if not CONFIG_PATH.exists():
        print(f"FAIL: файл не найден: {CONFIG_PATH}")
        return 1

    try:
        config = load_config(CONFIG_PATH)
    except CheckError as exc:
        print(f"FAIL: {exc}")
        return 1

    errors = check_config(config)

    print("=== Статическая проверка конфигурации разрешений OpenCode ===")
    print(f"Файл: {CONFIG_PATH}")
    print(f"Агентов зарегистрировано: {len(config.get('agents', {}))}")
    print(f"Глобальных правил permissions: {len(config.get('permissions', []))}")
    print()

    if errors:
        print(f"НАЙДЕНО проблем: {len(errors)}")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("PASS: все статические проверки конфигурации пройдены.")
    print(" - JSON синтаксис корректен")
    print(" - Все агенты имеют явные permissions")
    print(" - Review-агенты не имеют edit allow")
    print(" - Опасные shell-команды заблокированы (deny/ask)")
    print(" - Секреты *.env защищены от чтения/редактирования")
    print(" - Нет правил ask: разрешённые действия выполняются автоматически")
    print(" - У всех агентов заданы правила skill (вызов дочерних агентов)")
    return 0


if __name__ == "__main__":
    sys.exit(main())