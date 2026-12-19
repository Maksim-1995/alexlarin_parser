"""Источники вариантов не разделяют локальные файлы и метки B/C."""

from pathlib import Path
import json
from types import SimpleNamespace

import pymupdf
import pytest
import requests

import downloader
import pipeline_io
import variant_sources
from alexlarin_parser.sources import parsing as source_parsing, service as source_service
from variant_sources import (
    VariantContext, discover_catalog, select_variants, parse_variant_html,
    normalize_label, inspect_pdf, task_positions, prepare_sources,
)


def html(number=1, year=2013, *, png=True):
    return (f'''<html><title>Тренировочный\n вариант № {number} ЕГЭ-{year}</title>
    <a href="trvar{number}.pdf">PDF</a><img src="logo.png">
    <table><tr><td><table>
    <tr><td>Задание</td><td>Ответ</td></tr>
    <tr><td><b>В1</b></td><td>0,96</td></tr>
    <tr><td>С1</td><td>−2</td></tr>
    </table></td></tr></table>
    ''' + (f'<img src="trvar{number}.png">' if png else '') + '</html>').encode()


def pdf(labels=("B1", "B14", "C1", "C6")):
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((30, 40), "18 tasks (obsolete introduction)")
        for index, label in enumerate(labels):
            page.insert_text((30, 80 + 35 * index), f"{label}. Condition")
        return document.tobytes()


def png():
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 20, 20), False)
    pixmap.clear_with(255)
    return pixmap.tobytes("png")


def inspect_text_pdf(monkeypatch, text, context):
    """Проверить PDF с заданным текстовым слоем без реального файла."""
    page = SimpleNamespace(
        rect=pymupdf.Rect(0, 0, 595, 842), rotation_matrix=pymupdf.Matrix(1, 1),
        get_text=lambda kind=None: [] if kind == "words" else text,
    )
    class Document:
        def __len__(self):
            return 1
        def __iter__(self):
            return iter([page])
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
    monkeypatch.setattr(source_parsing.pymupdf, "open", lambda **kwargs: Document())
    return inspect_pdf(b"%PDF-test", context)


@pytest.mark.parametrize("source_manifest", [False, True])
def test_shared_atomic_json_preserves_existing_formats(tmp_path, source_manifest):
    value = {"source_label": "В1", "condition": r"$\frac{1}{2}$", "pages": [1, 2]}
    path = tmp_path / "nested" / "cache.json"
    write = variant_sources.atomic_json if source_manifest else pipeline_io.atomic_json

    write(path, value)

    expected = json.dumps(value, ensure_ascii=False, indent=2)
    if source_manifest:
        expected += "\n"
    assert path.read_bytes() == expected.encode("utf-8")
    assert list(path.parent.iterdir()) == [path]


def test_shared_atomic_json_preserves_previous_cache_when_replace_fails(tmp_path, monkeypatch):
    path = tmp_path / "cache.json"
    path.write_bytes(b'{"checked": true}')
    previous = path.read_bytes()

    def fail_replace(pending, destination):
        assert destination == path
        assert json.loads(pending.read_text()) == {"checked": False}
        assert path.read_bytes() == previous
        raise OSError("Замена кэша недоступна")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="Замена кэша"):
        variant_sources.atomic_json(path, {"checked": False})

    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]


def test_context_keys_paths_and_additional_versions_are_isolated(tmp_path):
    one = VariantContext.from_url("https://alexlarin.net/ege/2013/trvar1.html", tmp_path)
    another_year = VariantContext.from_url("https://alexlarin.net/ege/2026/trvar1.html", tmp_path)
    main = VariantContext.from_url("http://alexlarin.net/ege/2013/trvar4.html", tmp_path)
    extra = VariantContext.from_url("https://alexlarin.net/ege/2013/trvar4_2.html", tmp_path)
    assert one.variant_key == "ege_2013_trvar1"
    assert len({one.variant_key, another_year.variant_key, main.variant_key, extra.variant_key}) == 4
    assert main.source_url.startswith("https://")
    assert one.pdf_path == tmp_path / "input/variants/ege_2013_trvar1/source/trvar1.pdf"
    assert one.output_dir != another_year.output_dir
    assert one.archive_path.name == "ege_2013_trvar1_result.zip"
    assert extra.code == "trvar4_2"
    urls = ["trvar4*.html", "trvar4_star.html", "trvar4+.html", "trvar4_plus.html"]
    assert len({VariantContext.from_url("https://alexlarin.net/ege/2013/" + code, tmp_path).variant_key
                for code in urls}) == 4


def test_catalog_uses_actual_hrefs_and_selects_main_four(tmp_path):
    catalogue = discover_catalog(b'''<a href="ege/2013/trvar4_2.html">4</a>*
        <a href="ege/2013/trvar4.html">4</a>
        <a href="ege/2014/trvar52.html">52</a>''')
    assert select_variants([4], catalogue)[0]["source_url"].endswith("/2013/trvar4.html")
    assert catalogue[2]["year"] == 2014
    with pytest.raises(ValueError, match="не найден"):
        select_variants([1], catalogue)
    with pytest.raises(ValueError, match="однозначно"):
        select_variants([4], [*catalogue, catalogue[1]])


@pytest.mark.parametrize("original, expected", [("В01", "B1"), ("b14.", "B14"), ("С1", "C1"), ("C6)", "C6"), ("13.", "13")])
def test_only_explicit_visual_letter_normalization(original, expected):
    assert normalize_label(original) == expected


@pytest.mark.parametrize("invalid", ["A1", "А)", "Б)", "В)", "1.2", "C0", "B-1", 1])
def test_subtasks_and_invalid_labels_are_not_main_tasks(invalid):
    with pytest.raises(ValueError):
        normalize_label(invalid)


def test_html_answers_preserve_letter_identity_and_decimal_comma(tmp_path):
    context = VariantContext.from_url("https://alexlarin.net/ege/2013/trvar1.html", tmp_path)
    result = parse_variant_html(html(), context)
    assert result["answers"] == {"B1": "0,96", "C1": "−2"}
    assert result["answer_labels"] == {"B1": "В1", "C1": "С1"}
    assert result["resources"]["images"] == ["https://alexlarin.net/ege/2013/trvar1.png"]
    assert result["resources"]["js"] == []
    with pytest.raises(ValueError, match="другому варианту"):
        parse_variant_html(html(542, 2026), context)
    result = parse_variant_html(html(1, 2026), context)
    assert any("2026" in warning and "2013" in warning for warning in result["warnings"])
    with pytest.raises(ValueError, match="Год"):
        parse_variant_html(html(1, 2026).replace(b"2026", b""), context)


def test_actual_pdf_labels_override_obsolete_instruction_and_do_not_merge_b1_c1(tmp_path):
    context = VariantContext.from_url("https://alexlarin.net/ege/2013/trvar1.html", tmp_path)
    result = inspect_pdf(pdf(), context)
    assert result["source_labels"] == ["B1", "B14", "C1", "C6"]
    assert result["page_count"] == 1
    assert result["page_labels"] == [["B1", "B14", "C1", "C6"]]
    assert [p["original_label"] for p in result["page_positions"][0]] == ["B1.", "B14.", "C1.", "C6."]


@pytest.mark.parametrize("dash", ["-", "‐", "‑", "‒", "–", "—", "−"])
@pytest.mark.parametrize("last_year", [2013, 2014])
def test_exam_year_range_uses_end_year_with_unicode_dashes(tmp_path, monkeypatch, dash, last_year):
    """PDF7–12 используют U+2010; год URL не подменяется при несовпадении."""
    context = VariantContext.from_url("https://alexlarin.net/ege/2013/trvar7.html", tmp_path)
    header = f"Единый\u00a0государственный\u00a0экзамен, 2012{dash}{last_year}\u00a0г.\nТренировочный\u00a0вариант\u00a0№\u00a07"
    page = SimpleNamespace(
        rect=pymupdf.Rect(0, 0, 595, 842), rotation_matrix=pymupdf.Matrix(1, 1),
        get_text=lambda kind=None: [] if kind == "words" else header,
    )
    class Document:
        def __len__(self):
            return 1
        def __iter__(self):
            return iter([page])
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
    monkeypatch.setattr(source_parsing.pymupdf, "open", lambda **kwargs: Document())
    if last_year == 2013:
        result = inspect_pdf(b"%PDF-test", context)
        assert not any("год" in warning for warning in result["warnings"])
        assert context.year == 2013
    else:
        with pytest.raises(ValueError, match="другому году"):
            inspect_pdf(b"%PDF-test", context)


def test_confirmed_pdf_year_typo_requires_exact_url_variant_hash_and_year(tmp_path, monkeypatch):
    context = VariantContext.from_url("https://alexlarin.net/ege/2015/trvar81.html", tmp_path)
    header = "Единый\u00a0государственный\u00a0экзамен, 2014\u00a0г.\nТренировочный\u00a0вариант\u00a0№\u00a081"
    page = SimpleNamespace(
        rect=pymupdf.Rect(0, 0, 595, 842), rotation_matrix=pymupdf.Matrix(1, 1),
        get_text=lambda kind=None: [] if kind == "words" else header,
    )
    class Document:
        def __len__(self):
            return 1
        def __iter__(self):
            return iter([page])
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
    monkeypatch.setattr(source_parsing.pymupdf, "open", lambda **kwargs: Document())
    data = b"%PDF-test"
    monkeypatch.setattr(source_parsing, "PDF_YEAR_ERRATA", {
        context.source_url: {
            "variant_key": context.variant_key,
            "pdf_sha256": source_parsing.sha256(data).hexdigest(),
            "printed_year": 2014,
        }
    })
    result = inspect_pdf(data, context)
    assert any("2014" in warning and "SHA-256" in warning for warning in result["warnings"])
    with pytest.raises(ValueError, match="другому году"):
        inspect_pdf(b"%PDF-other", context)
    other = VariantContext.from_url("https://alexlarin.net/ege/2016/trvar81.html", tmp_path)
    with pytest.raises(ValueError, match="другому году"):
        inspect_pdf(data, other)


def test_wrong_pdf_number_is_rejected(monkeypatch, tmp_path):
    context = VariantContext.from_url("https://alexlarin.net/ege/2013/trvar1.html", tmp_path)
    with pytest.raises(ValueError, match="другому варианту"):
        inspect_text_pdf(monkeypatch, "ЕГЭ - 2013\nТренировочный вариант №2", context)


def test_confirmed_series_errata_requires_exact_sha256(monkeypatch, tmp_path):
    context = VariantContext.from_url("https://alexlarin.net/ege/2020/trvar287.html", tmp_path)
    expected = source_parsing.PDF_YEAR_ERRATA[context.source_url]["pdf_sha256"]
    class Digest:
        def __init__(self, value):
            self.value = value
        def hexdigest(self):
            return self.value
    header = "Единый государственный экзамен, 2019 г.\nТренировочный вариант № 287"
    monkeypatch.setattr(source_parsing, "sha256", lambda data: Digest(expected))
    result = inspect_text_pdf(monkeypatch, header, context)
    assert any("2019" in warning and "SHA-256" in warning for warning in result["warnings"])
    monkeypatch.setattr(source_parsing, "sha256", lambda data: Digest("0" * 64))
    with pytest.raises(ValueError, match="другому году"):
        inspect_text_pdf(monkeypatch, header, context)
    context522 = VariantContext.from_url("https://alexlarin.net/ege/2026/trvar522.html", tmp_path)
    assert source_parsing.PDF_YEAR_ERRATA[context522.source_url]["printed_year"] == 2025


def test_numeric_suffix_pdf_link_requires_single_candidate(tmp_path):
    context = VariantContext.from_url("https://alexlarin.net/ege/2020/trvar309.html", tmp_path)
    data = html(309, 2020).replace(b"trvar309.pdf", b"trvar309_1.pdf")
    result = parse_variant_html(data, context)
    assert result["resources"]["pdf"] == ["https://alexlarin.net/ege/2020/trvar309_1.pdf"]
    ambiguous = data.replace(b'<a href="trvar309_1.pdf">PDF</a>',
                             b'<a href="trvar309_1.pdf">PDF</a><a href="trvar309.pdf">PDF</a>')
    with pytest.raises(ValueError, match="однозначной"):
        parse_variant_html(ambiguous, context)
    other = data.replace(b"trvar309_1.pdf", b"trvar310_1.pdf")
    with pytest.raises(ValueError, match="однозначной"):
        parse_variant_html(other, context)


def test_double_number_pdf_requires_expected_in_header_pair(monkeypatch, tmp_path):
    context = VariantContext.from_url("https://alexlarin.net/ege/2025/trvar485.html", tmp_path)
    inspect_text_pdf(monkeypatch, "ЕГЭ - 2025\nТренировочный вариант №85/485", context)
    for bad in (
        "ЕГЭ - 2025\nТренировочный вариант №85/486",
        "ЕГЭ - 2025\nТренировочный вариант №85",
        "ЕГЭ - 2025\nТренировочный вариант №85/486\n485. Число",
    ):
        with pytest.raises(ValueError, match="другому варианту"):
            inspect_text_pdf(monkeypatch, bad, context)
    context505 = VariantContext.from_url("https://alexlarin.net/ege/2025/trvar505.html", tmp_path)
    inspect_text_pdf(monkeypatch, "ЕГЭ - 2025\nФинальный тренировочный вариант №105/505", context505)


def test_continuation_label_is_one_main_identity_across_pages(tmp_path):
    context = VariantContext.from_url("https://alexlarin.net/ege/2013/trvar1.html", tmp_path)
    with pymupdf.open() as document:
        for label in ("B1.", "B1.", "C1."):
            page = document.new_page()
            page.insert_text((30, 50), label + " continued")
        result = inspect_pdf(document.tobytes(), context)
    assert result["source_labels"] == ["B1", "C1"]
    assert result["page_labels"] == [["B1"], [], ["C1"]]


def test_split_label_across_pdf_blocks_uses_visual_adjacency_and_ignores_formula_numbers():
    from types import SimpleNamespace
    words = [
        (30, 50, 37, 60, "B", 2, 0, 0),
        (200, 80, 220, 90, "729.", 3, 0, 0),
        (37, 50, 42, 60, "8", 4, 0, 0),
        (30, 20, 43, 30, "B3", 5, 0, 0),
    ]
    page = SimpleNamespace(get_text=lambda kind: words, rotation_matrix=pymupdf.Matrix(1, 1))
    positions = task_positions(page)
    assert [p["source_label"] for p in positions] == ["B3", "B8"]
    assert positions[1]["original_label"] == "B8"


def test_numeric_condition_ending_with_period_is_not_task_label():
    from types import SimpleNamespace
    # №82: «основание равно 408.» в колонке меток набрано шрифтом условия.
    words = [
        (438, 37, 451, 53, "7.", 1, 0, 0),
        (438, 56, 458, 67, "408.", 2, 1, 0),
        (438, 263, 451, 280, "8.", 3, 0, 0),
    ]
    page = SimpleNamespace(get_text=lambda kind: words, rotation_matrix=pymupdf.Matrix(1, 1))
    assert [p["source_label"] for p in task_positions(page)] == ["7", "8"]


def test_numeric_label_font_height_filters_condition_numbers():
    from types import SimpleNamespace
    # №84/85/91: цифры условий другого размера (10/20/12.7 pt) не метки задач.
    words = [
        (438, 37, 451, 53, "7.", 1, 0, 0),
        (438, 59, 446, 69, "5.", 2, 0, 0),
        (166, 401, 179, 411, "16.", 3, 0, 0),
        (221, 468, 236, 488, "12.", 4, 0, 0),
        (438, 108, 451, 124, "8.", 5, 0, 0),
        (438, 263, 451, 279, "9.", 6, 0, 0),
    ]
    page = SimpleNamespace(get_text=lambda kind: words, rotation_matrix=pymupdf.Matrix(1, 1))
    assert [p["source_label"] for p in task_positions(page)] == ["7", "8", "9"]


def test_split_letter_sentence_with_day_is_not_label_and_keeps_numeric_tasks():
    from types import SimpleNamespace
    # №94: «с 30 апреля» в колонке меток не должна склеиваться в C30.
    words = [
        (438, 156, 446, 169, "1.", 16, 1, 0),
        (438, 230, 446, 243, "2.", 16, 7, 0),
        (438, 242, 443, 255, "с", 16, 8, 0),
        (446, 242, 456, 255, "30", 16, 8, 1),
        (459, 242, 490, 255, "апреля", 16, 8, 2),
    ]
    page = SimpleNamespace(get_text=lambda kind: words, rotation_matrix=pymupdf.Matrix(1, 1))
    assert [p["source_label"] for p in task_positions(page)] == ["1", "2"]


def test_bare_numeric_labels_allowed_only_in_confirmed_label_column():
    from types import SimpleNamespace
    # №99: у задач 5 и 7 точка потеряна, но они стоят в колонке меток тем же шрифтом.
    words = [
        (28, 337, 41, 351, "3.", 1, 0, 0),
        (28, 343, 36, 357, "5", 2, 0, 0),
        (28, 426, 41, 440, "6.", 3, 0, 0),
        (28, 481, 36, 495, "7", 4, 0, 0),
        (28, 510, 41, 524, "8.", 5, 0, 0),
        (400, 343, 408, 357, "10", 6, 0, 0),
        (28, 550, 36, 560, "9", 7, 0, 0),
    ]
    page = SimpleNamespace(get_text=lambda kind: words, rotation_matrix=pymupdf.Matrix(1, 1))
    assert [p["source_label"] for p in task_positions(page)] == ["3", "5", "6", "7", "8"]


@pytest.mark.parametrize("rotation", [0, 90])
def test_column_of_split_labels_is_found_beside_column_of_whole_labels(rotation):
    """PDF32: все метки левой колонки разделены, справа есть целые метки."""
    from types import SimpleNamespace
    visible = [
        (30, 40, 39, 56, "В", 1, 0, 0),
        (39, 40, 47, 56, "3", 2, 0, 0),
        (30, 180, 39, 196, "В", 3, 1, 0),
        (39, 180, 47, 196, "4", 4, 0, 0),
        (440, 40, 458, 56, "B7", 5, 0, 0),
        (65, 220, 72, 230, "В", 6, 0, 0),
        (73, 220, 98, 230, "2008", 6, 0, 1),
        (65, 250, 72, 260, "В", 7, 0, 0),
        (73, 250, 98, 260, "2009", 7, 0, 1),
    ]
    matrix = pymupdf.Matrix(rotation)
    words = [(*tuple(pymupdf.Rect(*w[:4]) * ~matrix), *w[4:]) for w in visible]
    page = SimpleNamespace(get_text=lambda kind: words, rotation_matrix=matrix)
    assert [p["source_label"] for p in task_positions(page)] == ["B3", "B4", "B7"]


def test_bare_numeric_labels_require_bold_and_label_font_height():
    from types import SimpleNamespace
    # Голая цифра условия в колонке меток (обычный шрифт) и полужирная
    # цифра другого размера не становятся метками задач.
    items = [
        ((28, 37, 41, 51, "3.", 1, 0, 0), "Calibri-Bold", 16),
        ((439, 37, 452, 51, "6.", 2, 0, 0), "Calibri-Bold", 16),
        ((28, 100, 38, 114, "45", 3, 0, 0), "TimesNewRomanPSMT", 4),
        ((439, 100, 449, 114, "270", 4, 0, 0), "TimesNewRomanPSMT", 4),
        ((28, 150, 38, 162, "4", 5, 0, 0), "Calibri-Bold", 16),
        ((28, 200, 38, 214, "5", 6, 0, 0), "Calibri-Bold", 16),
    ]
    words = [word for word, _, _ in items]
    spans = [{"bbox": word[:4], "font": font, "flags": flags}
             for word, font, flags in items]
    page = SimpleNamespace(
        get_text=lambda kind: {"blocks": [{"lines": [{"spans": spans}]}]}
        if kind == "dict" else words,
        rotation_matrix=pymupdf.Matrix(1, 1),
    )
    assert [p["source_label"] for p in task_positions(page)] == ["3", "5", "6"]


def test_split_letter_label_requires_bold_anchor():
    from types import SimpleNamespace
    # «C 1.» из условия обычным шрифтом не склеивается в метку C1.
    items = [
        ((439, 40, 457, 56, "B7", 1, 0, 0), "Calibri-Bold", 16),
        ((439, 180, 457, 196, "B9", 2, 0, 0), "Calibri-Bold", 16),
        ((64, 220, 72, 230, "2.", 3, 0, 0), "Calibri", 0),
        ((734, 353, 740, 364, "C", 4, 0, 0), "Calibri", 0),
        ((739, 353, 746, 364, "1.", 4, 0, 0), "Calibri", 0),
        ((439, 250, 446, 266, "C", 5, 0, 0), "Calibri-Bold", 16),
        ((446, 250, 453, 266, "1", 6, 0, 0), "Calibri-Bold", 16),
    ]
    words = [word for word, _, _ in items]
    spans = [{"bbox": word[:4], "font": font, "flags": flags}
             for word, font, flags in items]
    page = SimpleNamespace(
        get_text=lambda kind: {"blocks": [{"lines": [{"spans": spans}]}]}
        if kind == "dict" else words,
        rotation_matrix=pymupdf.Matrix(1, 1),
    )
    assert [p["source_label"] for p in task_positions(page)] == ["B7", "B9", "C1"]


def test_split_numeric_label_fragments_are_joined_and_not_tasks_one_and_three():
    from types import SimpleNamespace
    # PDF211/218/353/365 и др.: «13.» разбито на соседние слова «1» и «3.».
    items = [
        ((28, 37, 41, 51, "12.", 1, 0, 0), "Calibri-Bold", 16),
        ((28, 100, 35, 114, "1", 2, 0, 0), "Calibri-Bold", 16),
        ((35, 100, 46, 114, "3.", 3, 0, 0), "Calibri-Bold", 16),
        ((439, 37, 452, 51, "14.", 4, 0, 0), "Calibri-Bold", 16),
    ]
    words = [word for word, _, _ in items]
    spans = [{"bbox": word[:4], "font": font, "flags": flags}
             for word, font, flags in items]
    page = SimpleNamespace(
        get_text=lambda kind: {"blocks": [{"lines": [{"spans": spans}]}]}
        if kind == "dict" else words,
        rotation_matrix=pymupdf.Matrix(1, 1),
    )
    assert [p["source_label"] for p in task_positions(page)] == ["12", "13", "14"]


def test_non_bold_dotted_condition_number_is_not_task_label():
    from types import SimpleNamespace
    # PDF353: «1.» из условия обычным шрифтом не метка задачи.
    items = [
        ((28, 37, 41, 51, "12.", 1, 0, 0), "Calibri-Bold", 16),
        ((439, 37, 452, 51, "14.", 2, 0, 0), "Calibri-Bold", 16),
        ((589, 394, 598, 407, "1.", 3, 0, 0), "TimesNewRomanPSMT", 0),
    ]
    words = [word for word, _, _ in items]
    spans = [{"bbox": word[:4], "font": font, "flags": flags}
             for word, font, flags in items]
    page = SimpleNamespace(
        get_text=lambda kind: {"blocks": [{"lines": [{"spans": spans}]}]}
        if kind == "dict" else words,
        rotation_matrix=pymupdf.Matrix(1, 1),
    )
    assert [p["source_label"] for p in task_positions(page)] == ["12", "14"]


def test_split_cyrillic_letter_in_sentence_with_year_is_not_task_label():
    """В PDF7 «В 2008 году» начинается в body-indent рядом с меткой B13."""
    words = [
        (30, 20, 44, 30, "B1", 1, 0, 0),
        (430, 200, 452, 214, "B13", 2, 0, 0),
        (465, 202, 472, 212, "В", 2, 1, 0),
        (475, 202, 495, 212, "2008", 2, 1, 1),
        (499, 202, 520, 212, "году", 2, 1, 2),
        (430, 300, 437, 310, "С", 3, 0, 0),
        (438, 300, 443, 310, "1", 4, 0, 0),
    ]
    page = SimpleNamespace(get_text=lambda kind: words, rotation_matrix=pymupdf.Matrix(1, 1))

    assert [item["source_label"] for item in task_positions(page)] == ["B1", "B13", "C1"]


@pytest.mark.parametrize("rotation", [0, 90])
def test_small_vertex_at_start_of_pdf_block_does_not_start_task(rotation):
    from types import SimpleNamespace
    # C₁ continues B11 on the next body line, at the task-label indent.
    visible = [(30, 100, 55, 116, "B11", 1, 0, 0),
               (30, 118, 39, 127, "C1", 2, 0, 0),
               (30, 180, 48, 196, "C1", 3, 0, 0)]
    matrix = pymupdf.Matrix(rotation)
    words = [(*tuple(pymupdf.Rect(*w[:4]) * ~matrix), *w[4:]) for w in visible]
    page = SimpleNamespace(get_text=lambda kind: words, rotation_matrix=matrix)
    positions = task_positions(page)
    assert [p["source_label"] for p in positions] == ["B11", "C1"]
    assert positions[1]["y"] == pytest.approx(180)


def test_rotated_pdf_positions_match_rendered_page_coordinates():
    with pymupdf.open() as document:
        page = document.new_page(width=595, height=842)
        page.insert_text((40, 700), "B1. Condition")
        original = pymupdf.Rect(*page.get_text("words")[0][:4])
        page.set_rotation(90)
        position = task_positions(page)[0]
        expected = original * page.rotation_matrix
        assert position["x"] == pytest.approx(expected.x0)
        assert position["y"] == pytest.approx(expected.y0)
        assert 0 <= position["x"] < page.rect.width
        assert 0 <= position["y"] < page.rect.height


def test_sources_download_once_then_reuse_bound_manifest(tmp_path, monkeypatch):
    context = VariantContext.from_url("https://alexlarin.net/ege/2013/trvar1.html", tmp_path)
    files = {"html": html(), "pdf": pdf(), "png": png()}
    calls = []
    def download(url):
        calls.append(url)
        return files[url.rsplit(".", 1)[1]]
    monkeypatch.setattr(downloader, "download_bytes", download)
    result = prepare_sources(context)
    assert context.download_count == 3
    assert result["html_answers"]["B1"] == "0,96"
    assert result["answer_images"] == [context.source_dir / "trvar1.png"]
    manifest = json.loads((context.source_dir / "source_manifest.json").read_text())
    assert manifest["variant_key"] == context.variant_key
    assert manifest["files"]["trvar1.png"]["url"].endswith("/2013/trvar1.png")
    monkeypatch.setattr(downloader, "download_bytes", lambda url: pytest.fail("Повторная сеть запрещена"))
    resumed = VariantContext.from_url(context.source_url, tmp_path)
    prepare_sources(resumed, local_only=True)
    assert resumed.download_count == 0


def test_missing_answer_image_is_warning_and_keeps_conditions(tmp_path, monkeypatch):
    context = VariantContext.from_url("https://alexlarin.net/ege/2013/trvar1.html", tmp_path)
    def download(url):
        if url.endswith("png"):
            raise requests.ConnectionError("нет PNG")
        return html() if url.endswith("html") else pdf()
    monkeypatch.setattr(downloader, "download_bytes", download)
    def no_range(context, url):
        raise requests.ConnectionError("нет PNG")
    monkeypatch.setattr(source_service, "download_ranged_source", no_range)
    result = prepare_sources(context)
    assert result["source_labels"] == ["B1", "B14", "C1", "C6"]
    assert not result["answer_images"]
    assert any("нет PNG" in warning for warning in result["warnings"])


def test_other_variant_manifest_cannot_bind_same_image_filename(tmp_path, monkeypatch):
    context = VariantContext.from_url("https://alexlarin.net/ege/2013/trvar1.html", tmp_path)
    monkeypatch.setattr(downloader, "download_bytes", lambda url: html() if url.endswith("html") else pdf() if url.endswith("pdf") else png())
    prepare_sources(context)
    manifest_path = context.source_dir / "source_manifest.json"
    data = json.loads(manifest_path.read_text())
    data["variant_key"] = "ege_2013_trvar2"
    manifest_path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="другому варианту"):
        prepare_sources(context)


def test_error_html_is_not_written_as_pdf(tmp_path, monkeypatch):
    context = VariantContext.from_url("https://alexlarin.net/ege/2013/trvar1.html", tmp_path)
    monkeypatch.setattr(downloader, "download_bytes", lambda url: html() if url.endswith("html") else b"<html>error</html>")
    with pytest.raises(ValueError, match="PDF"):
        prepare_sources(context)
    assert not context.pdf_path.exists()


def test_old_542_files_are_never_used_for_variant_one(tmp_path, monkeypatch):
    legacy = tmp_path / "input"
    legacy.mkdir()
    for suffix in ("html", "pdf", "png", "js"):
        (legacy / f"trvar542.{suffix}").write_bytes(b"do not use")
    context = VariantContext.from_url("https://alexlarin.net/ege/2013/trvar1.html", tmp_path)
    monkeypatch.setattr(downloader, "download_bytes", lambda url: pytest.fail("Нет разрешённого локального источника"))
    with pytest.raises(FileNotFoundError, match="trvar1.html"):
        prepare_sources(context, local_only=True)
    assert not context.html_path.exists()


def test_ranges_validate_offsets_total_and_count_each_request(tmp_path, monkeypatch):
    data = b"0123456789abcdefg"
    context = VariantContext.from_url("https://alexlarin.net/ege/2013/trvar1.html", tmp_path)
    class Response:
        status_code = 206
        def __init__(self, start, end):
            self.content = data[start:end + 1]
            self.headers = {"Content-Range": f"bytes {start}-{end}/{len(data)}", "ETag": '"fixed"'}
        def raise_for_status(self):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
    def get(url, headers, timeout):
        start, end = map(int, headers["Range"][6:].split("-"))
        return Response(start, min(end, len(data) - 1))
    monkeypatch.setattr(source_service.requests, "get", get)
    assert variant_sources.download_ranged_source(context, "https://example.org/source", chunk_size=8) == data
    assert context.download_count == 3


@pytest.mark.parametrize("header, body", [("bytes 1-8/17", b"12345678"), ("bytes 0-7/17", b"short"), ("bytes 0-7/*", b"01234567")])
def test_ranges_reject_invalid_response_without_partial_source(tmp_path, monkeypatch, header, body):
    context = VariantContext.from_url("https://alexlarin.net/ege/2013/trvar1.html", tmp_path)
    class Response:
        status_code = 206
        headers = {"Content-Range": header}
        content = body
        def raise_for_status(self):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
    monkeypatch.setattr(source_service.requests, "get", lambda *args, **kwargs: Response())
    with pytest.raises(ValueError, match="Range"):
        variant_sources.download_ranged_source(context, "https://example.org/source", chunk_size=8)
    assert context.download_count == 1
    assert not context.pdf_path.exists()
