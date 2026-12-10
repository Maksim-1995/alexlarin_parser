"""Панель читает локальные доказательства; обработка всегда подставная."""

import json
import socket
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pytest

import control
from alexlarin_parser import control_reports as reports
from alexlarin_parser.context import VariantContext
from alexlarin_parser.io import file_sha256


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def context(base, number=1, suffix=""):
    return VariantContext.from_url(
        f"https://alexlarin.net/ege/2014/trvar{number}{suffix}.html", base
    )


def catalogue(base, numbers):
    path = base / "input/catalogue/trvar.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f'<a href="{context(base, n).source_url}">{n}</a>' for n in numbers)
    )


def state(base, number=1, status="FAILED"):
    c = context(base, number)
    return {
        "variant_key": c.variant_key,
        "number": number,
        "year": c.year,
        "source_url": c.source_url,
        "status": status,
        "result_current_attempt": False,
        "debug_dir": str(c.debug_dir / "runs/first"),
        "cache_dir": str(c.cache_dir),
    }


def manifest(base, states, run="first", date="2026-12-01T10:00:00+00:00", **kwargs):
    return write(
        base / "reports" / run / "manifest.json",
        {
            "run_id": run,
            "started_at": date,
            "variants": states,
            "status": "FAILED",
            **kwargs,
        },
    )


def attempt(index=1, **kwargs):
    return {
        "attempt": index,
        "started_at": f"2026-12-01T10:00:{index:02d}+00:00",
        "stage": "ocr",
        "provider": "gemini",
        "model": "model",
        "status": "RECEIVED",
        "seconds": 1,
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        **kwargs,
    }


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Панель попыталась обратиться в сеть")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    import requests

    monkeypatch.setattr(requests.sessions.Session, "request", forbidden)


def test_latest_uses_valid_dates_not_filename_or_mtime(tmp_path, capsys):
    older = manifest(
        tmp_path, [state(tmp_path)], run="zzz", date="2026-12-01T15:00:00+05:00"
    )
    newer = manifest(
        tmp_path, [state(tmp_path, 2)], run="aaa", date="2026-12-01T10:01:00Z"
    )
    manifest(tmp_path, [state(tmp_path)], run="future", date="invalid")
    write(tmp_path / "reports/broken/manifest.json", [])
    older.touch()
    reports.show_latest(tmp_path)
    out = capsys.readouterr().out
    assert f"Манифест: {newer}" in out
    assert "№2; год 2014" in out
    assert "Ответов: неизвестно" in out
    assert "Некорректный манифест" in out


@pytest.mark.parametrize("broken", [None, "{", "[]", '{"variants": []}'])
def test_missing_or_damaged_manifest(tmp_path, capsys, broken):
    if broken:
        path = tmp_path / "reports/bad/manifest.json"
        path.parent.mkdir(parents=True)
        path.write_text(broken)
    reports.show_latest(tmp_path)
    assert "не найдены" in capsys.readouterr().out


@pytest.mark.parametrize("numbers", [[1], [1, 2]])
def test_single_and_batch_report(tmp_path, capsys, numbers):
    states = [state(tmp_path, n, "NEEDS_REVIEW") for n in numbers]
    for s in states:
        s.update(
            page_count=3,
            task_count=20,
            answers_count=19,
            missing_answers=["C6"],
            image_count=2,
            ocr_calls=4,
            classification_calls=1,
            seconds=12,
            ocr_provenance={"provider": "groq"},
            classification_provenance={"provider": "openrouter"},
            warnings=["Нужна сверка"],
            error="ошибка",
        )
    manifest(tmp_path, states)
    reports.show_latest(tmp_path)
    out = capsys.readouterr().out
    for n in numbers:
        assert f"№{n}; год 2014" in out
    for text in [
        "Страниц: 3",
        "Ответов: 19",
        "C6",
        "groq",
        "openrouter",
        "Нужна сверка",
        "ошибка",
    ]:
        assert text in out


def test_http_statistics_deduplicate_resume_durable_and_variant_copies(tmp_path):
    rows = [
        attempt(),
        attempt(2, status="FAILED", http_status=429, usage=None),
        attempt(3, status="SKIPPED"),
        attempt(4, status="STARTED", usage=None),
    ]
    s = state(tmp_path)
    s.update(attempts=rows, usage={"total_tokens": 9999})
    manifest(tmp_path, [s], usage={"total_tokens": 99999})
    write(tmp_path / "reports/first/ege_2014_trvar1.json", s)
    manifest(
        tmp_path, [s], run="resume", date="2026-12-02T00:00:00Z", resume_from="first"
    )
    for row in rows:
        write(
            tmp_path
            / f"input/variants/x/debug/runs/first/attempt_{row['attempt']}.json",
            row,
        )
    final = attempt(4, usage=None, status="INTERRUPTED")
    write(tmp_path / "reports/pilot/workspace/debug/attempt_004.json", final)
    stats, _ = reports.provider_statistics(tmp_path)
    result = stats["gemini"]
    assert result["attempts"] == 3
    assert result["success"] == result["errors"] == result["interrupted"] == 1
    assert result["total_tokens"] == 12
    assert result["unknown_usage"] == 2
    assert result["cost"] is None
    assert result["error_reasons"] == {"HTTP 429": 1}


@pytest.mark.parametrize(
    "reason,fields",
    [
        ("HTTP 400", {"http_status": 400}),
        ("HTTP 401", {"http_status": 401}),
        ("HTTP 403", {"http_status": 403}),
        ("HTTP 429", {"http_status": 429}),
        ("HTTP 503", {"http_status": 503}),
        ("HTTP 413", {"http_status": 413}),
        ("timeout", {"error_kind": "timeout"}),
        ("остальные ошибки", {"error_kind": "validation"}),
    ],
)
def test_error_reasons(tmp_path, reason, fields):
    s = state(tmp_path)
    s["attempts"] = [attempt(status="FAILED", **fields)]
    manifest(tmp_path, [s])
    stats, _ = reports.provider_statistics(tmp_path)
    assert stats["gemini"]["error_reasons"] == {reason: 1}


def test_unknown_partial_usage_and_explicit_zero_cost(tmp_path):
    s = state(tmp_path)
    s["attempts"] = [
        attempt(usage={"prompt_tokens": 0, "cost": 0}),
        attempt(2, usage=None),
        attempt(3, status="SKIPPED"),
    ]
    manifest(tmp_path, [s])
    stats, _ = reports.provider_statistics(tmp_path)
    result = stats["gemini"]
    assert result["prompt_tokens"] == 0
    assert result["completion_tokens"] is result["total_tokens"] is None
    assert result["cost"] == 0
    assert result["unknown_cost"] == 1
    assert result["unknown_usage"] == 2


def test_pilot_aggregates_without_identified_attempts_are_ignored(tmp_path):
    write(
        tmp_path / "reports/pilot/summary.json",
        {"http_calls": 900, "usage": {"total_tokens": 900}},
    )
    s = state(tmp_path)
    s["attempts"] = [attempt(started_at=None)]
    manifest(tmp_path, [s])
    stats, issues = reports.provider_statistics(tmp_path)
    assert stats == {}
    assert issues


def saved_result(base, status="SUCCESS"):
    """Настоящие маленькие Excel/ZIP и verification, без модели/поддельного API."""
    from alexlarin_parser.exporting.archive import create_zip
    from alexlarin_parser.exporting.metadata import prepare_about_metadata
    from alexlarin_parser.exporting.workbook import write_excel

    c = context(base)
    c.output_dir.mkdir(parents=True)
    c.archive_path.parent.mkdir(parents=True)
    task = {
        "task_num": 1,
        "source_label": "B1",
        "condition": "Условие",
        "answer": "1",
        "solution": "",
        "image_name": "",
        "exams_id": 25,
        "topics_id": 32,
    }
    metadata = prepare_about_metadata(
        {"source_url": c.source_url, "year": 2014, "code": c.code}
    )
    write_excel([task], metadata, c.output_dir / "tasks.xlsx")
    create_zip(
        c.output_dir / "tasks.xlsx", c.output_dir, c.archive_path, image_files=[]
    )
    s = state(base, status=status)
    s.update(
        result_current_attempt=True,
        result={
            "excel_path": str(c.output_dir / "tasks.xlsx"),
            "archive_path": str(c.archive_path),
            "image_files": [],
        },
        task_count=1,
        answers_count=1,
        review_fingerprint="saved-fingerprint",
        content_reviewed=status == "SUCCESS",
        warnings=[] if status == "SUCCESS" else ["Проверить формулу"],
        missing_answers=[],
    )
    debug = Path(s["debug_dir"])
    write(debug / "verification.json", {**s, "tasks": [task]})
    write(
        debug / "export_verification.json",
        {
            "variant_key": c.variant_key,
            "source_url": c.source_url,
            "tasks": [{"task_num": 1, "image_name": ""}],
        },
    )
    write(
        c.debug_dir / "content_review.json",
        {"approved": status == "SUCCESS", "fingerprint": s["review_fingerprint"]},
    )
    manifest(base, [s])
    failed = state(base)
    failed["previous_result"] = {
        "excel_sha256": file_sha256(c.output_dir / "tasks.xlsx"),
        "archive_sha256": file_sha256(c.archive_path),
    }
    manifest(base, [failed], run="second", date="2026-12-02T00:00:00Z")
    return c, s, failed


@pytest.mark.parametrize("status", ["SUCCESS", "NEEDS_REVIEW"])
def test_preserved_result_after_failed_attempt(tmp_path, status):
    catalogue(tmp_path, [1])
    saved_result(tmp_path, status)
    states, _ = reports.variant_states(tmp_path)
    assert states[0]["status"] == status
    assert states[0]["latest_attempt"] == "FAILED"
    assert states[0]["result_status"] == status
    assert states[0]["task_count"] == states[0]["answers_count"] == 1


@pytest.mark.parametrize(
    "damage", ["excel", "zip", "review", "fingerprint", "content", "both_archives"]
)
def test_missing_or_changed_artifacts_never_become_success(tmp_path, damage):
    catalogue(tmp_path, [1])
    c, s, failed = saved_result(tmp_path)
    if damage == "excel":
        (c.output_dir / "tasks.xlsx").unlink()
    elif damage == "zip":
        c.archive_path.unlink()
    elif damage == "review":
        write(
            c.debug_dir / "content_review.json",
            {"approved": False, "fingerprint": "saved-fingerprint"},
        )
    elif damage == "fingerprint":
        write(
            Path(s["debug_dir"]) / "verification.json", {"review_fingerprint": "wrong"}
        )
    elif damage == "content":
        (c.output_dir / "tasks.xlsx").write_bytes(b"corrupt")
    else:
        # Независимо от структурной целостности изменённые байты не совпадут со снимком.
        failed["previous_result"]["excel_sha256"] = "different"
        manifest(tmp_path, [failed], run="second", date="2026-12-02T00:00:00Z")
    states, _ = reports.variant_states(tmp_path)
    assert states[0]["status"] == "UNKNOWN"
    assert reports.next_variants(tmp_path) == []


def test_isolated_results_and_suffixes_do_not_replace_main_state(tmp_path):
    catalogue(tmp_path, [1, 2, 3])
    path = tmp_path / "input/catalogue/trvar.html"
    path.write_text(
        path.read_text() + f'<a href="{context(tmp_path, 2, "*").source_url}">2*</a>'
    )
    _context, s, _ = saved_result(tmp_path)
    fresh = deepcopy(s)
    fresh["status"] = "FAILED"
    manifest(tmp_path, [fresh], run="fresh", date="2026-12-03T00:00:00Z", fresh_ai=True)
    isolated = state(tmp_path, 2)
    isolated["debug_dir"] = str(tmp_path / "reports/workspace/debug")
    manifest(tmp_path, [isolated], run="pilot")
    manifest(tmp_path / "reports/pilot/workspace", [state(tmp_path, 3)])
    states, _ = reports.variant_states(tmp_path)
    assert len(states) == 3
    assert [s["status"] for s in states] == ["SUCCESS", "NOT_STARTED", "NOT_STARTED"]


def test_next_five_gaps_failed_and_orphans(tmp_path):
    catalogue(tmp_path, [1, 3, 5, 6, 8, 10, 11, 12])
    manifest(tmp_path, [state(tmp_path, 3)])
    c = context(tmp_path, 5)
    c.output_dir.mkdir(parents=True)
    (c.output_dir / "tasks.xlsx").write_bytes(b"unverified")
    assert [s["number"] for s in reports.next_variants(tmp_path)] == [1, 6, 8, 10, 11]


@pytest.mark.parametrize("kind", ["missing", "corrupt", "ambiguous"])
def test_bad_catalogue_is_reported(tmp_path, kind):
    if kind == "corrupt":
        catalogue(tmp_path, [])
    elif kind == "ambiguous":
        catalogue(tmp_path, [1])
        path = tmp_path / "input/catalogue/trvar.html"
        path.write_text(
            path.read_text()
            + '<a href="https://alexlarin.net/ege/2013/trvar1.html">1</a>'
        )
    with pytest.raises((ValueError, FileNotFoundError)):
        reports.next_variants(tmp_path)


def test_corrupt_history_prevents_automatic_selection(tmp_path):
    catalogue(tmp_path, [1])
    write(tmp_path / "reports/bad/manifest.json", [])
    with pytest.raises(ValueError, match="неполна"):
        reports.next_variants(tmp_path)


@pytest.mark.parametrize("answer", ["", "нет", "no", "y", "да нет"])
def test_next_requires_explicit_confirmation(tmp_path, monkeypatch, answer):
    catalogue(tmp_path, [1, 3])
    monkeypatch.setattr(control, "ROOT", tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: answer)
    run = Mock()
    monkeypatch.setattr(control.subprocess, "run", run)
    control.process_next_variants()
    run.assert_not_called()


@pytest.mark.parametrize("numbers", [list(range(1, 11)), [1, 3, 6, 8, 10, 11, 12, 14, 16, 18]])
@pytest.mark.parametrize("code", [0, 1, 2, 130])
def test_confirmed_next_uses_exact_cli_selection(tmp_path, monkeypatch, numbers, code):
    catalogue(tmp_path, numbers + [20])
    monkeypatch.setattr(control, "ROOT", tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: "да")
    run = Mock(return_value=Mock(returncode=code))
    monkeypatch.setattr(control.subprocess, "run", run)
    assert control.process_next_variants() == code
    run.assert_called_once_with(
        [
            control.sys.executable,
            "-u",
            str(tmp_path / "main.py"),
            "--batch",
            ",".join(map(str, numbers)),
            "--max-variants",
            "10",
        ],
        cwd=tmp_path,
        check=False,
    )


@pytest.mark.parametrize("error", [KeyboardInterrupt, EOFError])
def test_confirmation_interrupt_never_starts_processing(tmp_path, monkeypatch, error):
    catalogue(tmp_path, [1])
    monkeypatch.setattr(control, "ROOT", tmp_path)
    inputs = iter(["12", error])

    def feed(_):
        value = next(inputs)
        if isinstance(value, type):
            raise value
        return value

    monkeypatch.setattr("builtins.input", feed)
    run = Mock()
    monkeypatch.setattr(control.subprocess, "run", run)
    control.main()
    run.assert_not_called()


def test_local_menu_sections_without_network_or_subprocess(
    tmp_path, monkeypatch, capsys
):
    catalogue(tmp_path, [1, 2])
    saved_result(tmp_path)
    monkeypatch.setattr(control, "ROOT", tmp_path)
    run = Mock(side_effect=AssertionError("subprocess запрещён"))
    monkeypatch.setattr(control.subprocess, "run", run)
    inputs = iter(["6", "7", "8", "9", "10", "11", "0"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    control.main()
    run.assert_not_called()
    out = capsys.readouterr().out
    assert "SUCCESS: 1" in out
    assert "NOT_STARTED: 1" in out
    assert "Процент обработки: 50.00%" in out


def test_artifact_witness_binds_review_to_exact_run_and_files(tmp_path):
    catalogue(tmp_path, [1])
    c, _state, _ = saved_result(tmp_path)
    # Без следующего снимка и исходного PDF остаётся только исторический аудит.
    (tmp_path / "reports/second/manifest.json").unlink()
    hashes = {
        "variant_key": c.variant_key,
        "excel_sha256": file_sha256(c.output_dir / "tasks.xlsx"),
        "archive_sha256": file_sha256(c.archive_path),
    }
    write(
        tmp_path / "reports/pilot/artifact_check.json",
        {"run_id": "different", "variants": [hashes]},
    )
    assert reports.variant_states(tmp_path)[0][0]["status"] == "UNKNOWN"
    write(
        tmp_path / "reports/pilot/artifact_check.json",
        {"run_id": "first", "variants": [hashes]},
    )
    assert reports.variant_states(tmp_path)[0][0]["status"] == "SUCCESS"


def test_new_review_result_supersedes_old_success(tmp_path):
    catalogue(tmp_path, [1])
    _context, s, failed = saved_result(tmp_path)
    s = deepcopy(s)
    s.update(
        status="NEEDS_REVIEW",
        warnings=["Новая выдача требует проверки"],
        content_reviewed=False,
    )
    manifest(tmp_path, [s], run="third", date="2026-12-03T00:00:00Z")
    manifest(tmp_path, [failed], run="fourth", date="2026-12-04T00:00:00Z")
    assert reports.variant_states(tmp_path)[0][0]["status"] == "NEEDS_REVIEW"


def test_catalogue_checksum_rejects_modified_html(tmp_path):
    catalogue(tmp_path, [1])
    write(tmp_path / "input/catalogue/trvar.json", {"sha256": "wrong"})
    with pytest.raises(ValueError, match="контрольной сумме"):
        reports.next_variants(tmp_path)


def test_no_next_variants_does_not_ask_for_confirmation(tmp_path, monkeypatch):
    catalogue(tmp_path, [1])
    manifest(tmp_path, [state(tmp_path)])
    monkeypatch.setattr(control, "ROOT", tmp_path)
    monkeypatch.setattr(
        "builtins.input", Mock(side_effect=AssertionError("Не спрашивать"))
    )
    run = Mock()
    monkeypatch.setattr(control.subprocess, "run", run)
    assert control.process_next_variants() is None
    run.assert_not_called()


def test_invalid_variant_identity_is_not_a_valid_report(tmp_path):
    s = state(tmp_path)
    s["variant_key"] = "foreign"
    manifest(tmp_path, [s])
    assert reports.manifests(tmp_path)[0] == []


def test_simulated_attempt_excluded_even_if_manifest_copy_lacks_marker(tmp_path):
    s = state(tmp_path)
    s["attempts"] = [attempt()]
    manifest(tmp_path, [s])
    write(
        tmp_path / "reports/pilot/debug/attempt_001_ocr.json",
        attempt(transport="simulated"),
    )
    stats, issues = reports.provider_statistics(tmp_path)
    assert stats == {}
    assert any("подставные" in issue for issue in issues)


def test_cost_from_corresponding_raw_response(tmp_path):
    write(tmp_path / "reports/pilot/debug/attempt_001_ocr.json", attempt(cost=None))
    write(
        tmp_path / "reports/pilot/debug/response_001_ocr.json", {"usage": {"cost": 0}}
    )
    stats, _ = reports.provider_statistics(tmp_path)
    assert stats["gemini"]["cost"] == 0
    assert stats["gemini"]["unknown_cost"] == 0


def test_uncertain_review_result_is_visible_with_reasons(tmp_path, capsys):
    catalogue(tmp_path, [1])
    c, _state, _ = saved_result(tmp_path, "NEEDS_REVIEW")
    c.archive_path.unlink()
    reports.show_progress(tmp_path, status="NEEDS_REVIEW")
    out = capsys.readouterr().out
    assert "UNKNOWN" in out
    assert "Проверить формулу" in out
    assert "Выдача не подтверждена" in out


def test_current_fingerprint_without_historical_snapshot(tmp_path):
    from alexlarin_parser.pipeline import _apply_content_review

    catalogue(tmp_path, [1])
    c, s, _ = saved_result(tmp_path)
    (tmp_path / "reports/second/manifest.json").unlink()
    c.pdf_path.parent.mkdir(parents=True)
    c.pdf_path.write_bytes(b"source bytes for fingerprint only")
    metadata = {"source_url": c.source_url, "year": c.year}
    write(c.debug_dir / "source_inspection.json", {"metadata": metadata})
    verification_path = Path(s["debug_dir"]) / "verification.json"
    verification = json.loads(verification_path.read_text())
    check = {"warnings": [], "missing_answers": []}
    _apply_content_review(
        c,
        {"pdf_path": c.pdf_path, "metadata": metadata},
        verification["tasks"],
        s["result"],
        check,
    )
    s["review_fingerprint"] = verification["review_fingerprint"] = check[
        "review_fingerprint"
    ]
    write(verification_path, verification)
    write(
        c.debug_dir / "content_review.json",
        {"approved": True, "fingerprint": check["review_fingerprint"]},
    )
    manifest(tmp_path, [s])
    assert reports.variant_states(tmp_path)[0][0]["status"] == "SUCCESS"
    c.pdf_path.write_bytes(b"changed source bytes")
    assert reports.variant_states(tmp_path)[0][0]["status"] == "UNKNOWN"


def test_control_accepts_ten_variants_and_rejects_eleven(monkeypatch):
    inputs = iter(["51", "60"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    assert control.get_range() == (51, 60)
    inputs = iter(["51", "61"])
    with pytest.raises(ValueError, match="не более 10"):
        control.get_range()


def test_control_next_ten_preserves_selection_filters(tmp_path):
    catalogue(tmp_path, list(range(1, 16)))
    manifest(tmp_path, [state(tmp_path, 3)])
    c = context(tmp_path, 5)
    c.output_dir.mkdir(parents=True)
    (c.output_dir / "tasks.xlsx").write_bytes(b"unverified")
    assert [s["number"] for s in reports.next_variants(tmp_path, limit=10)] == [
        1, 2, 4, 6, 7, 8, 9, 10, 11, 12,
    ]


def test_control_range_passes_ten_to_cli(monkeypatch):
    inputs = iter(["2", "51", "60", "0"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    run = Mock()
    monkeypatch.setattr(control, "run_parser", run)
    control.main()
    run.assert_called_once_with("--batch", "51-60", "--max-variants", "10")


def test_control_resume_passes_ten_to_cli(tmp_path, monkeypatch):
    path = tmp_path / "manifest.json"
    path.write_text("{}")
    inputs = iter(["5", str(path), "0"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    run = Mock()
    monkeypatch.setattr(control, "run_parser", run)
    control.main()
    run.assert_called_once_with("--resume", str(path), "--max-variants", "10")
