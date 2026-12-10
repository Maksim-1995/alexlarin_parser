"""Локальные отчёты панели: чтение доказательств без запуска конвейера."""

import math
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from .context import VariantContext
from .io import file_sha256, read_json
from .sources.catalogue import load_catalogue, select_variants

UNKNOWN = "неизвестно"


def timestamp(value):
    """Принимать только явные ISO-даты с часовым поясом, без догадок по mtime."""
    try:
        result = datetime.fromisoformat(value)
        return result.astimezone(UTC) if result.tzinfo else None
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def manifests(base, *, nested=False):
    """Вернуть корректные запуски по дате и список неполных свидетельств."""
    directory = Path(base) / "reports"
    paths = (
        directory.rglob("manifest.json")
        if nested
        else directory.glob("*/manifest.json")
    )
    records, issues = [], []
    for path in sorted(paths):
        data = read_json(path)
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("run_id"), str)
            or not data["run_id"]
            or not timestamp(data.get("started_at"))
            or not isinstance(data.get("variants"), list)
            or not data["variants"]
            or any(
                not isinstance(v, dict)
                or not v.get("variant_key")
                or not isinstance(v.get("source_url"), str)
                for v in data["variants"]
            )
        ):
            issues.append(f"Некорректный манифест: {path}")
            continue
        try:
            contexts = [
                VariantContext.from_url(v["source_url"], base) for v in data["variants"]
            ]
            if any(
                c.variant_key != v["variant_key"]
                for c, v in zip(contexts, data["variants"])
            ) or len({c.variant_key for c in contexts}) != len(contexts):
                raise ValueError("идентичность варианта")
        except (ValueError, TypeError):
            issues.append(f"Некорректная идентичность вариантов: {path}")
            continue
        records.append((path, data))
    records.sort(key=lambda item: (timestamp(item[1]["started_at"]), str(item[0])))
    return records, issues


def show_value(value):
    """Не подменять отсутствие поля нулём или пустым списком."""
    if value is None:
        return UNKNOWN
    if isinstance(value, list):
        return "; ".join(map(str, value)) or "нет"
    return str(value)


def _path(base, value):
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else Path(base) / path


def _exists(base, result, field):
    path = _path(base, result.get(field))
    return "да" if path and path.is_file() else ("нет" if path else UNKNOWN)


def show_latest(base):
    """Показать последний корректный основной запуск, включая пакетные запуски."""
    records, issues = manifests(base)
    for issue in issues:
        print(issue)
    if not records:
        print("Корректные манифесты запусков не найдены")
        return
    path, report = records[-1]
    for label, field in (
        ("Запуск", "run_id"),
        ("Дата", "started_at"),
        ("Итоговый статус", "status"),
        ("Время запуска, с", "seconds"),
    ):
        print(f"{label}: {show_value(report.get(field))}")
    print(
        "Номера вариантов:",
        show_value([v.get("number", UNKNOWN) for v in report["variants"]]),
    )
    for state in report["variants"]:
        print(
            f"\n№{show_value(state.get('number'))}; год {show_value(state.get('year'))}; {state['variant_key']}"
        )
        for label, field in (
            ("Статус попытки", "status"),
            ("Страниц", "page_count"),
            ("Задач", "task_count"),
            ("Ответов", "answers_count"),
            ("Отсутствующие ответы", "missing_answers"),
            ("Изображений", "image_count"),
            ("OCR-запросов", "ocr_calls"),
            ("Классификаций", "classification_calls"),
            ("Время, с", "seconds"),
            ("Предупреждения", "warnings"),
            ("Ошибка", "error"),
        ):
            value = state.get(field)
            display = (
                "нет"
                if field == "error" and field in state and value is None
                else show_value(value)
            )
            print(f"  {label}: {display}")
        for stage in ("ocr", "classification"):
            provenance = state.get(f"{stage}_provenance")
            print(f"  Провайдер {stage}: {show_value(provenance)}")
        result = state.get("result") or state.get("previous_result") or {}
        if not isinstance(result, dict):
            result = {}
        print(
            f"  Выдача текущей попытки: {show_value(state.get('result_current_attempt'))}"
        )
        print(
            f"  Excel: {_exists(base, result, 'excel_path')}; ZIP: {_exists(base, result, 'archive_path')}"
        )
    print(f"Манифест: {path}")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def collect_attempts(base):
    """Объединить копии HTTP-попыток по времени отправки, этапу и исполнителю.

    Номер attempt локален клиенту и при resume начинается заново. Полная дата
    отправки сохраняется при копировании истории. Агрегаты и diagnostics сюда
    не входят. Пилот учитывается только через такую же фактическую запись.
    """
    records, issues = manifests(base, nested=True)
    candidates = []
    for _, report in records:
        for state in report["variants"]:
            attempts = state.get("attempts", [])
            if isinstance(attempts, list):
                candidates.extend(attempts)
    # Durable-записи дополняют недофинализированные манифесты. Отдельные
    # variant.json рядом с manifest не нужны: это копии того же состояния.
    paths = list(
        (Path(base) / "input" / "variants").glob("*/debug/runs/*/attempt_*.json")
    )
    paths.extend((Path(base) / "reports").rglob("attempt_*.json"))
    for path in sorted(paths):
        attempt = read_json(path)
        if not isinstance(attempt, dict):
            issues.append(f"Не читается HTTP-журнал: {path}")
        else:
            response = read_json(
                path.with_name(path.name.replace("attempt_", "response_", 1))
            )
            if (
                isinstance(response, dict)
                and isinstance(response.get("usage"), dict)
                and attempt.get("cost") is None
                and _number(response["usage"].get("cost"))
            ):
                attempt["cost"] = response["usage"]["cost"]
            candidates.append(attempt)

    def identity(attempt):
        return (
            timestamp(attempt.get("started_at")),
            attempt.get("stage"),
            attempt.get("provider"),
            attempt.get("model"),
        )

    simulated = {
        identity(a)
        for a in candidates
        if isinstance(a, dict) and a.get("transport") in {"simulated", "fake", "mock"}
    }
    unique = {}
    excluded = 0
    for attempt in candidates:
        if not isinstance(attempt, dict) or attempt.get("status") == "SKIPPED":
            continue
        date = timestamp(attempt.get("started_at"))
        if (
            not date
            or not attempt.get("provider")
            or attempt.get("stage") not in {"ocr", "classification"}
            or type(attempt.get("attempt")) is not int
            or attempt["attempt"] < 1
        ):
            excluded += 1
            continue
        key = identity(attempt)
        if key in simulated:
            continue
        old = unique.get(key)
        # Финальная durable-запись предпочтительнее STARTED; непустые поля
        # финальной записи дополняют более раннюю копию, не создавая новую попытку.
        if old is None:
            unique[key] = dict(attempt)
        elif old.get("status") == "STARTED" or attempt.get("status") != "STARTED":
            unique[key].update({k: v for k, v in attempt.items() if v is not None})
    if simulated:
        issues.append(f"Исключены подставные HTTP-попытки: {len(simulated)}")
    if excluded:
        issues.append(
            f"Записей без однозначной идентичности HTTP (исключены): {excluded}"
        )
    return list(unique.values()), issues


def provider_statistics(base):
    """Считать только фактические попытки; None означает отсутствие измерений."""
    attempts, issues = collect_attempts(base)
    groups = defaultdict(list)
    for attempt in attempts:
        groups[attempt["provider"]].append(attempt)
    result = {}
    for provider, rows in sorted(groups.items()):
        errors = Counter()
        for row in rows:
            if row.get("status") != "FAILED":
                continue
            code = row.get("http_status")
            if _number(code) and code >= 400:
                reason = f"HTTP {code}"
            elif (
                row.get("error_kind") == "timeout"
                or "timeout" in str(row.get("error", "")).lower()
            ):
                reason = "timeout"
            else:
                reason = "остальные ошибки"
            errors[reason] += 1
        summary = {
            "attempts": len(rows),
            "success": sum(r.get("status") == "RECEIVED" for r in rows),
            "errors": sum(r.get("status") == "FAILED" for r in rows),
            "interrupted": sum(
                r.get("status") in {"INTERRUPTED", "STARTED"} for r in rows
            ),
            "error_reasons": dict(errors),
        }
        summary["transports"] = dict(Counter(r.get("transport", "unknown") for r in rows))
        summary["success_percent"] = round(summary["success"] * 100 / len(rows), 2)
        for field in (
            "seconds",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "reasoning_tokens",
            "neurons",
            "cost",
        ):
            values = []
            for row in rows:
                usage = row.get("usage") if isinstance(row.get("usage"), dict) else {}
                value = (
                    row.get(field) if field in {"seconds", "cost", "neurons"} else usage.get(field)
                )
                if field == "cost" and value is None:
                    value = usage.get("cost")
                if _number(value):
                    values.append(value)
            summary[field] = sum(values) if values else None
            summary[f"unknown_{field}"] = len(rows) - len(values)
        summary["unknown_usage"] = sum(
            not isinstance(r.get("usage"), dict)
            or any(
                not _number(r["usage"].get(k))
                for k in ("prompt_tokens", "completion_tokens", "total_tokens")
            )
            for r in rows
        )
        result[provider] = summary
    return result, issues


def show_providers(base):
    stats, issues = provider_statistics(base)
    for issue in issues:
        print(issue)
    print(
        "AI-статистика: идентифицированные HTTP-попытки, включая изолированные пилоты."
    )
    print(
        "Сводки пилотов без первичных попыток не учитываются; историческая полнота не гарантируется."
    )
    if not stats:
        print("Фактические HTTP-попытки не найдены")
    for provider, data in stats.items():
        print(
            f"\n{provider}: HTTP={data['attempts']}, успех={data['success']}, ошибки={data['errors']}, "
            f"прерваны/незавершены={data['interrupted']}, успешность={data['success_percent']}%"
        )
        for label, field in (
            ("Время запросов, с", "seconds"),
            ("Известные входные токены", "prompt_tokens"),
            ("Известные выходные токены", "completion_tokens"),
            ("Известные всего токены", "total_tokens"),
            ("Reasoning tokens (часть выходных)", "reasoning_tokens"),
            ("Cloudflare Neurons", "neurons"),
            ("Известная стоимость USD", "cost"),
        ):
            print(
                f"  {label}: {show_value(data[field])}; без измерения: {data[f'unknown_{field}']}"
            )
        print(f"  Транспорт: {data['transports']}")
        print(f"  Неизвестный/неполный usage: {data['unknown_usage']}")
        reasons = {
            k: data["error_reasons"].get(k, 0)
            for k in (
                "HTTP 400",
                "HTTP 401",
                "HTTP 403",
                "HTTP 429",
                "HTTP 503",
                "timeout",
                "остальные ошибки",
            )
        }
        reasons.update(data["error_reasons"])
        print("  Причины ошибок:", reasons)


def _canonical_state(base, report, state):
    """Основная выдача определяется путями, а не названием пилотного отчёта."""
    try:
        context = VariantContext.from_url(state["source_url"], base)
        if context.variant_key != state["variant_key"] or report.get("fresh_ai"):
            return False
        cache = _path(base, state.get("cache_dir"))
        if cache and cache.resolve() != context.cache_dir.resolve():
            return False
        result = state.get("result") or {}
        if not isinstance(result, dict):
            return False
        for field, expected in (
            ("excel_path", context.output_dir / "tasks.xlsx"),
            ("archive_path", context.archive_path),
        ):
            path = _path(base, result.get(field))
            if path and path.resolve() != expected.resolve():
                return False
        debug = _path(base, state.get("debug_dir"))
        return not debug or debug.resolve().is_relative_to(context.debug_dir.resolve())
    except (ValueError, KeyError, TypeError):
        return False


def _validate_saved_result(base, context, state):
    """Проверить нынешние файлы штатным валидатором по сохранённой verification.

    Нормализация повторяется только в памяти, никакие артефакты не пишутся.
    Содержательная проверка берётся из существующего review, а не создаётся.
    """
    from .exporting.service import (
        _validate_result,
        format_condition_tables,
        normalize_answer,
    )
    from .formatting.html import add_subtask_breaks
    from .formatting.latex import normalize_condition

    debug = _path(base, state.get("debug_dir"))
    if debug is None:
        raise ValueError("нет пути к verification")
    verification = read_json(debug / "verification.json")
    exported = read_json(debug / "export_verification.json")
    if (
        not isinstance(verification, dict)
        or not isinstance(exported, dict)
        or verification.get("variant_key") != context.variant_key
        or verification.get("source_url") != context.source_url
        or exported.get("variant_key") != context.variant_key
        or exported.get("source_url") != context.source_url
        or verification.get("review_fingerprint") != state.get("review_fingerprint")
        or not state.get("review_fingerprint")
    ):
        raise ValueError("нет согласованной verification/fingerprint")
    images = {t["task_num"]: t["image_name"] for t in exported["tasks"]}
    tasks = []
    for original in verification["tasks"]:
        task = dict(original)
        task["image_name"] = images[task["task_num"]]
        condition = re.sub(
            r"\[ИЗОБРАЖЕНИЕ\s*:[^\]]*\]", "", task["condition"], flags=re.IGNORECASE
        ).strip()
        try:
            task["condition"] = add_subtask_breaks(
                normalize_condition(format_condition_tables(condition))
            )
        except ValueError:
            task["condition"] = condition
        try:
            task["answer"] = normalize_answer(task["answer"])
        except ValueError:
            pass
        tasks.append(task)
    _validate_result(
        tasks,
        {"source_url": context.source_url},
        context.output_dir,
        context.archive_path,
    )
    if len(tasks) != state.get("task_count"):
        raise ValueError("число задач не совпадает с манифестом")
    return verification, len(tasks), sum(bool(t["answer"].strip()) for t in tasks)


def _bound_to_artifacts(
    base, context, state, verification, following, artifact_snapshot=None
):
    """Связать fingerprint с файлами либо с ближайшим снимком прежней выдачи."""
    # Снимок непосредственно следующей попытки сделан до её экспорта. Он
    # подтверждает сохранность прежней выдачи, даже если изменился форматтер.
    snapshots = [artifact_snapshot or {}]
    if following:
        snapshots.append(following.get("previous_result") or {})
    for snapshot in snapshots:
        if all(
            snapshot.get(field) == file_sha256(path)
            for field, path in (
                ("excel_sha256", context.output_dir / "tasks.xlsx"),
                ("archive_sha256", context.archive_path),
            )
        ):
            return True
    from .pipeline import _apply_content_review

    inspection = read_json(context.debug_dir / "source_inspection.json")
    if not isinstance(inspection, dict) or not isinstance(
        inspection.get("metadata"), dict
    ):
        return False
    check = {
        "warnings": [],
        "missing_answers": [],
        "corrections": state.get("corrections"),
    }
    result = state["result"]
    _apply_content_review(
        context,
        {"pdf_path": context.pdf_path, "metadata": inspection["metadata"]},
        verification["tasks"],
        result,
        check,
    )
    return check["review_fingerprint"] == state["review_fingerprint"]


def variant_states(base):
    """Разделить последнюю попытку, пригодный результат и наличие файлов."""
    catalogue = load_catalogue(base, local_only=True)
    catalogue_path = Path(base) / "input/catalogue/trvar.html"
    saved = read_json(catalogue_path.with_suffix(".json"))
    if (
        isinstance(saved, dict)
        and saved.get("sha256") is not None
        and (saved["sha256"] != file_sha256(catalogue_path))
    ):
        raise ValueError(
            "Локальный каталог не соответствует сохранённой контрольной сумме"
        )
    numbers = sorted(
        {row["number"] for row in catalogue if row["code"] == f"trvar{row['number']}"}
    )
    if not numbers:
        raise ValueError("Локальный каталог не содержит основных вариантов")
    main = select_variants(
        numbers, catalogue
    )  # неоднозначный каталог не даёт полную статистику
    records, issues = manifests(base)
    history = defaultdict(list)
    artifact_snapshots = {}
    for path in sorted((Path(base) / "reports").glob("*/artifact_check.json")):
        data = read_json(path)
        if isinstance(data, dict) and isinstance(data.get("variants"), list):
            for row in data["variants"]:
                if (
                    isinstance(row, dict)
                    and data.get("run_id")
                    and row.get("variant_key")
                ):
                    artifact_snapshots[(data["run_id"], row["variant_key"])] = row
    for path, report in records:
        for state in report["variants"]:
            if _canonical_state(base, report, state):
                history[state["variant_key"]].append((path, report, state))
    result = []
    for entry in main:
        context = VariantContext.from_url(entry["source_url"], base)
        rows = history[entry["variant_key"]]
        excel = (context.output_dir / "tasks.xlsx").is_file()
        archive = context.archive_path.is_file()
        item = {
            **entry,
            "status": "NOT_STARTED",
            "latest_attempt": rows[-1][2].get("status") if rows else None,
            "result_status": None,
            "excel_exists": excel,
            "archive_exists": archive,
            "reasons": [],
            "task_count": None,
            "answers_count": None,
        }
        candidates = [
            s
            for _, _, s in rows
            if s.get("result_current_attempt") is True
            and s.get("status") in {"SUCCESS", "NEEDS_REVIEW"}
        ]
        # Только последний опубликованный результат: старый SUCCESS не может
        # заместить более новую выдачу NEEDS_REVIEW даже при одинаковых файлах.
        if candidates:
            state = candidates[-1]
            item["result_status"] = state["status"]
            item["reasons"] = list(state.get("warnings") or [])
            if state.get("missing_answers"):
                item["reasons"].append(
                    f"Отсутствуют ответы: {state['missing_answers']}"
                )
            try:
                verification, tasks, answers = _validate_saved_result(
                    base, context, state
                )
                index = next(i for i, row in enumerate(rows) if row[2] is state)
                following = rows[index + 1][2] if index + 1 < len(rows) else None
                snapshot = artifact_snapshots.get(
                    (rows[index][1]["run_id"], context.variant_key)
                )
                if not _bound_to_artifacts(
                    base, context, state, verification, following, snapshot
                ):
                    raise ValueError(
                        "fingerprint/хеши не подтверждают актуальные файлы"
                    )
                if state["status"] == "SUCCESS":
                    review = read_json(context.debug_dir / "content_review.json")
                    if (
                        state.get("content_reviewed") is not True
                        or not isinstance(review, dict)
                        or review.get("approved") is not True
                        or review.get("fingerprint") != state.get("review_fingerprint")
                        or verification.get("status") != "SUCCESS"
                        or state.get("warnings")
                        or state.get("missing_answers")
                        or verification.get("warnings")
                        or verification.get("missing_answers")
                        or answers != tasks
                    ):
                        raise ValueError(
                            "нет подтверждённой содержательной сверки этой выдачи"
                        )
                item.update(
                    status=state["status"], task_count=tasks, answers_count=answers
                )
            except Exception as error:  # noqa: BLE001 — повреждённые локальные артефакты
                # Повреждение локального артефакта не должно закрывать панель.
                item["status"] = "UNKNOWN"
                item["reasons"].append(
                    f"Выдача не подтверждена: {type(error).__name__}: {error}"
                )
        elif rows:
            item["status"] = (
                "FAILED" if item["latest_attempt"] == "FAILED" else "UNKNOWN"
            )
        elif excel or archive or context.variant_dir.exists() or issues:
            item["status"] = "UNKNOWN"
            item["reasons"].append(
                "Есть локальные данные или неполная история без подтверждённого результата"
            )
        result.append(item)
    return result, issues


def next_variants(base, *, limit=5):
    """До limit первых NOT_STARTED; каталог читается с local_only=True."""
    states, issues = variant_states(base)
    if issues:
        raise ValueError("История запусков неполна: " + "; ".join(issues))
    return [s for s in states if s["status"] == "NOT_STARTED"][:limit]


def show_variants(rows):
    if not rows:
        print("Варианты не найдены")
    for state in rows:
        print(
            f"№{state['number']} | {state['year']} | {state['variant_key']} | {state['status']} | {state['source_url']}"
        )
        if "latest_attempt" in state:
            print(
                f"  Последняя попытка: {show_value(state['latest_attempt'])}; "
                f"последний результат: {show_value(state['result_status'])}; "
                f"Excel: {state['excel_exists']}; ZIP: {state['archive_exists']}"
            )
        for reason in state.get("reasons", []):
            print(f"  {reason}")


def show_progress(base, *, status=None):
    states, issues = variant_states(base)
    for issue in issues:
        print(issue)
    if status:
        show_variants(
            [
                s
                for s in states
                if s["status"] == status
                or (status == "NEEDS_REVIEW" and s["result_status"] == "NEEDS_REVIEW")
            ]
        )
        return
    counts = Counter(s["status"] for s in states)
    total = len(states)
    processed = counts["SUCCESS"] + counts["NEEDS_REVIEW"]
    print(f"Основных вариантов каталога: {total}; обработано: {processed}")
    for name in ("SUCCESS", "NEEDS_REVIEW", "FAILED", "NOT_STARTED", "UNKNOWN"):
        print(f"{name}: {counts[name]}")
    print(f"Процент обработки: {processed * 100 / total if total else 0:.2f}%")
    print(
        f"Подтверждённая содержательная проверка: {counts['SUCCESS'] * 100 / total if total else 0:.2f}%"
    )
    print(
        f"Существующих итоговых архивов основных вариантов: {sum(s['archive_exists'] for s in states)}"
    )
    for field in ("task_count", "answers_count"):
        known = [s[field] for s in states if s[field] is not None]
        print(
            f"{field} по подтверждённым актуальным результатам: {sum(known) if known else UNKNOWN}"
        )
    if counts["UNKNOWN"]:
        print("Неопределённые состояния (исключены из автоматического выбора):")
        show_variants([s for s in states if s["status"] == "UNKNOWN"])
    if issues:
        print(
            "История неполна; неопределённые варианты не предлагаются к автоматической обработке."
        )
