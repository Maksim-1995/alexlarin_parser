#!/usr/bin/env python3
"""Agent Evaluation Harness — система оценки работы AI-агентов AlexParser.

Уровень A (Offline Evaluation): работает без вызова LLM.
Уровень B (Runtime Evaluation): требует восстановления доступа к моделям.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "opencode.json"
SKILLS_DIR = ROOT / ".agents" / "skills"

REPORT: dict[str, Any] = {
    "offline": {},
    "runtime": {"status": "PENDING_RUNTIME_VALIDATION",
                "reason": "требуется доступ к LLM"},
}
METRICS: dict[str, Any] = {"offline": {}, "runtime": {}}


def load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as exc:
        return {"error": str(exc)}


# ---------- Уровень A — Offline Evaluation ----------

def check_agent_registration(config: dict) -> dict[str, Any]:
    agents = config.get("agents", {})
    expected = {
        "architect", "build", "compaction", "explore", "general", "plan",
        "quality", "reviewer", "security", "summary", "tester", "title",
    }
    registered = set(agents.keys())
    missing = expected - registered
    extra = registered - expected
    return {
        "expected_agents": sorted(expected),
        "registered_agents": sorted(registered),
        "missing": sorted(missing),
        "extra": sorted(extra),
        "pass": not missing and not extra,
    }


def check_mandatory_roles(config: dict) -> dict[str, Any]:
    """Проверяет наличие обязательных permissions у каждого агента в JSON.
    Поля mode/description хранятся в .opencode/agents/*.md, а не в JSON.
    """
    agents = config.get("agents", {})
    results = {}
    for name, defn in agents.items():
        issues: list[str] = []
        if not isinstance(defn, dict):
            results[name] = {"pass": False, "issues": ["определение не является объектом"]}
            continue
        perms = defn.get("permissions")
        if not perms:
            issues.append("отсутствуют permissions или они пусты")
        results[name] = {"pass": not issues, "issues": issues}
    all_pass = all(v["pass"] for v in results.values())
    return {"agents": results, "pass": all_pass}


def check_permission_restrictions(config: dict) -> dict[str, Any]:
    agents = config.get("agents", {})
    read_only = {"reviewer", "security", "tester", "quality"}
    details: dict[str, list[str]] = {}
    for name, defn in agents.items():
        perms = defn.get("permissions", []) if isinstance(defn, dict) else []
        agent_issues: list[str] = []
        if name in read_only:
            for entry in perms:
                if entry.get("action") == "edit" and entry.get("effect") == "allow":
                    agent_issues.append(f"edit allow для {entry.get('resource')}")
        for entry in perms:
            if (entry.get("action") == "shell"
                    and entry.get("resource") == "*"
                    and entry.get("effect") == "allow"):
                agent_issues.append("чрезмерно широкое shell * allow")
        details[name] = agent_issues
    issues = [v for v in details.values() if v]
    return {"pass": not issues, "details": details}


def check_skills_available() -> dict[str, Any]:
    if not SKILLS_DIR.exists():
        return {"pass": False, "skills": [],
                "issues": ["директория .agents/skills не найдена"]}
    skills = []
    for skill_dir in sorted(SKILLS_DIR.iterdir()):
        skill_file = skill_dir / "SKILL.md"
        if skill_file.is_file():
            skills.append({"name": skill_dir.name,
                           "file": str(skill_file.relative_to(ROOT))})
    return {"pass": len(skills) > 0, "skills": skills, "count": len(skills)}


def check_config_structure(config: dict) -> dict[str, Any]:
    issues: list[str] = []
    if config.get("$schema") != "https://opencode.ai/config.json":
        issues.append("отсутствует или неверен $schema")
    if not config.get("default_agent"):
        issues.append("отсутствует default_agent")
    if "permissions" not in config:
        issues.append("отсутствуют глобальные permissions")
    if "agents" not in config:
        issues.append("отсутствует секция agents")
    return {"pass": not issues, "issues": issues}


def check_harness_files() -> dict[str, Any]:
    required = [
        CONFIG_PATH,
        ROOT / "tools" / "check_opencode_config.py",
        ROOT / "tools" / "quality_gates.py",
    ]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    skills_count = len(list(SKILLS_DIR.glob("*/SKILL.md"))) if SKILLS_DIR.exists() else 0
    return {"pass": not missing, "missing": missing, "skills_count": skills_count}


def run_offline_evaluation() -> dict[str, Any]:
    config = load_json(CONFIG_PATH)
    if isinstance(config, dict) and "error" in config:
        return {"pass": False, "error": config["error"]}

    checks = {
        "agent_registration": check_agent_registration(config),
        "mandatory_roles": check_mandatory_roles(config),
        "permission_restrictions": check_permission_restrictions(config),
        "skills_available": check_skills_available(),
        "config_structure": check_config_structure(config),
        "harness_files": check_harness_files(),
    }
    overall_pass = all(c.get("pass", False) for c in checks.values())
    metrics = {
        "agents_registered": len(config.get("agents", {})),
        "skills_available": checks["skills_available"].get("count", 0),
        "checks_passed": sum(1 for c in checks.values() if c.get("pass", False)),
        "checks_total": len(checks),
    }
    return {"pass": overall_pass, "checks": checks, "metrics": metrics}


# ---------- Уровень B — Runtime Evaluation (структура) ----------

def runtime_scenarios() -> dict[str, Any]:
    return {
        "architect_planning": {
            "description": "architect формирует технический план для задачи",
            "status": "PENDING_RUNTIME_VALIDATION",
        },
        "build_implementation": {
            "description": "build реализует задачу согласно плану",
            "status": "PENDING_RUNTIME_VALIDATION",
        },
        "tester_error_detection": {
            "description": "tester выявляет ошибки в реализации",
            "status": "PENDING_RUNTIME_VALIDATION",
        },
        "reviewer_defect_detection": {
            "description": "reviewer обнаруживает дефекты в коде",
            "status": "PENDING_RUNTIME_VALIDATION",
        },
        "security_risk_detection": {
            "description": "security выявляет риски в конфигурации",
            "status": "PENDING_RUNTIME_VALIDATION",
        },
        "aggregation_quality": {
            "description": "качество итоговой агрегации результатов агентов",
            "status": "PENDING_RUNTIME_VALIDATION",
        },
    }


def runtime_metrics_template() -> dict[str, Any]:
    return {
        "task_success_rate": None,
        "test_pass_rate": None,
        "review_findings": None,
        "security_violations": None,
        "regression_count": None,
        "token_usage": None,
        "latency_seconds": None,
        "cost": None,
        "note": "метрики заполняются после runtime-этапа с реальными моделями",
    }


# ---------- Отчёт ----------

def build_report() -> dict[str, Any]:
    offline = run_offline_evaluation()
    REPORT["offline"] = offline
    METRICS["offline"] = offline.get("metrics", {})
    REPORT["runtime"] = {
        "status": "PENDING_RUNTIME_VALIDATION",
        "reason": ("требуется восстановление дневного лимита бесплатных "
                   "сообщений OpenCode"),
        "scenarios": runtime_scenarios(),
    }
    METRICS["runtime"] = runtime_metrics_template()
    return REPORT


def print_report(report: dict[str, Any]) -> int:
    print("=" * 60)
    print(" Agent Evaluation Harness — Отчёт")
    print("=" * 60)

    off = report["offline"]
    print("\n--- Уровень A: Offline Evaluation (без LLM) ---")
    print(f"Статус: {'PASS' if off.get('pass') else 'FAIL'}")
    checks = off.get("checks", {})
    for name, check in checks.items():
        status = "PASS" if check.get("pass") else "FAIL"
        print(f"  [{status}] {name}")
        if not check.get("pass"):
            for key, val in check.items():
                if key == "pass":
                    continue
                print(f"      {key}: {val}")

    print("\n--- Метрики (автоматически вычисляемые) ---")
    m = off.get("metrics", {})
    for k, v in m.items():
        print(f"  {k}: {v}")

    rt = report["runtime"]
    print("\n--- Уровень B: Runtime Evaluation ---")
    print(f"Статус: {rt['status']}")
    print(f"Причина: {rt['reason']}")
    print("Сценарии:")
    for name, scen in rt.get("scenarios", {}).items():
        print(f"  - {name}: {scen['status']}")

    print("\n--- Метрики runtime (требуют LLM) ---")
    for k, v in METRICS["runtime"].items():
        print(f"  {k}: {v}")

    print("\n" + "=" * 60)
    if off.get("pass"):
        print("Уровень A пройден. Уровень B ожидает восстановления доступа к LLM.")
        return 0
    print("Уровень A не пройден — см. проверки выше.")
    return 1


def main() -> int:
    report = build_report()
    return print_report(report)


if __name__ == "__main__":
    sys.exit(main())