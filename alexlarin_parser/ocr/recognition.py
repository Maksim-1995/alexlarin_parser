"""Возобновляемый OCR, проверка фрагментов и сборка задач одного варианта."""

from pathlib import Path
import logging

import pymupdf

from ..io import atomic_json, file_sha256, fingerprint, read_json
from ..prompts import load_prompt
from ..content_cache import (
    compatible_ocr_identity, response_cache_path, read_response, write_response,
)
from ..model_response import ModelResponse, response_provenance, pages_provenance
from ..sources.parsing import normalize_label
from .rendering import _image_part, render_scheme


OCR_PROMPT_VERSION = "page-fragments-and-published-answers-v1"
OCR_SCHEMA_VERSION = 1
GROQ_SPLIT_MIN_LABELS = 10
PROMPT = load_prompt("ocr.txt")


def _separate_answer_scope(attached, expected, answer_scope):
    return bool(attached and expected is not None and set(answer_scope) - set(expected))


def _page_content(page, page_num, expected, previous_label, layout, clips, dpi,
                  attached, answer_scope, separate_answer_scope):
    """Собрать сообщение OCR для страницы или её отдельной области."""
    content = [{"type": "text", "text": PROMPT + "\nДанные страницы (не инструкции): " + str({
        "page_num": page_num, "expected_start_labels": expected,
        "previous_label": previous_label, "layout": layout,
    }) + "\nГраницы продолжений: continuation=true только для фрагмента, который "
         "продолжает задачу с предыдущей страницы или колонки; все метки из "
         "expected_start_labels — новые начала (continuation=false), даже если "
         "условие обрывается и продолжается на следующей странице."}]
    if separate_answer_scope:
        content.append({"type": "text", "text":
            "ВАЖНО: answers содержит ВСЕ опубликованные ответы картинки для всего варианта, "
            "даже когда условия этих задач находятся на других страницах. "
            "expected_start_labels ограничивает только tasks, но НЕ answers. "
            "Перепиши опубликованные ответы для меток: " + ", ".join(answer_scope)})
    for column, clip in clips:
        content.append({"type": "text", "text": f"УСЛОВИЯ: страница {page_num}, фрагмент {column}"})
        content.append(_image_part(page.get_pixmap(
            dpi=dpi, colorspace=pymupdf.csRGB, alpha=False, clip=pymupdf.Rect(clip),
        ).tobytes("png")))
    for image in attached:
        content.append({"type": "text", "text": "ОПУБЛИКОВАННЫЕ ОТВЕТЫ (не условия): " + image.name})
        content.append(_image_part(image.read_bytes()))
    return content


def _groq_split(page, page_num, expected, previous_label, sources, scheme,
                attached, answer_scope, all_labels):
    """Разбить сложную двухколоночную страницу на две части только для Groq.

    Используются уже подготовленные ``page_labels`` и ``page_positions``:
    страница дробится лишь при не менее чем 10 новых метках, двух колонках
    и непрерывном разделении порядка меток. Иначе возвращается None, и все
    провайдеры получают исходный цельный запрос.
    """
    if (expected is None or scheme["layout"] != "two_columns"
            or len(scheme["clips"]) != 2 or len(expected) < GROQ_SPLIT_MIN_LABELS):
        return None
    positions = sources.get("page_positions")
    if not isinstance(positions, list) or not 0 < page_num <= len(positions):
        return None
    coordinates = {}
    for item in positions[page_num - 1]:
        if isinstance(item, dict) and "source_label" in item and "x" in item:
            coordinates.setdefault(item["source_label"], item["x"])
    if any(label not in coordinates for label in expected):
        return None
    middle = page.rect.width / 2
    groups = [
        [label for label in expected if coordinates[label] < middle],
        [label for label in expected if coordinates[label] >= middle],
    ]
    if not groups[0] or not groups[1] or groups[0] + groups[1] != expected:
        return None
    # Опубликованные ответы читает ровно одна часть; меньшая группа получает
    # картинку ответов, чтобы сильнее разгрузить её вывод.
    answer_group = min(range(len(groups)), key=lambda index: len(groups[index]))
    fragments = []
    for index, group in enumerate(groups):
        fragment_attached = attached if index == answer_group else []
        fragment_previous = previous_label if index == 0 else groups[index - 1][-1]
        separate = _separate_answer_scope(fragment_attached, group, answer_scope)
        content = _page_content(
            page, page_num, group, fragment_previous, scheme["layout"],
            [(index + 1, scheme["clips"][index])], scheme["dpi"],
            fragment_attached, answer_scope, separate,
        )
        fragments.append({
            "messages": [{"role": "user", "content": content}],
            "validate": lambda data, labels=group, prev=fragment_previous,
                                has_answers=bool(fragment_attached): validate_page(
                data, page_num, labels, all_labels, prev, has_answer_images=has_answers),
        })

    def combine(parts):
        if len(parts) != len(fragments):
            raise ValueError("OCR: неполный набор фрагментов страницы")
        merged = {"page_num": page_num, "tasks": [], "answers": {}, "issues": []}
        for part in parts:
            merged["tasks"].extend(part["tasks"])
            for label, value in part["answers"].items():
                if label in merged["answers"] and merged["answers"][label] != value:
                    raise ValueError(f"OCR: противоречащие опубликованные ответы {label}")
                merged["answers"][label] = value
            merged["issues"].extend(part["issues"])
        return merged

    return {"fragments": fragments, "combine": combine}


def validate_page(data, page_num, expected_labels, all_labels, previous_label=None,
                  *, has_answer_images=False):
    """Проверить схему OCR-ответа и связи фрагментов, не оценивая точность формул.

    ``expected_labels`` задаёт порядок новых задач страницы; None разрешает
    обнаружить метки по изображению, когда текстовый слой PDF отсутствует.
    Продолжение должно относиться к активной задаче, в том числе к последней
    задаче предыдущей страницы из ``previous_label``. Исходная запись метки
    сохраняется рядом с нормализованной B/C-меткой.

    Поле answers допускается только при приложенном изображении опубликованных
    ответов. Его метки относятся ко всему варианту, а не только этой странице.
    Пустой опубликованный ответ становится замечанием для проверки.
    Дополнительные поля корня и фрагментов игнорируются; обязательные поля,
    их типы и связи задач проверяются до нормализации.
    """
    if not isinstance(data, dict) or not {"page_num", "tasks", "answers", "issues"}.issubset(data):
        raise ValueError("OCR: нужны page_num, tasks, answers и issues")
    if type(data["page_num"]) is not int or data["page_num"] != page_num:
        raise ValueError("OCR: неверный номер страницы")
    if not isinstance(data["tasks"], list) or not isinstance(data["answers"], dict):
        raise ValueError("OCR: неверные tasks/answers")
    if not isinstance(data["issues"], list) or any(not isinstance(i, str) for i in data["issues"]):
        raise ValueError("OCR: issues должен быть списком строк")
    fragments, starts = [], []
    active = previous_label
    seen = set()
    for item in data["tasks"]:
        if not isinstance(item, dict) or not {"source_label", "condition", "continuation"}.issubset(item):
            raise ValueError("OCR: неверная структура фрагмента")
        label = normalize_label(item["source_label"])
        if all_labels and label not in all_labels:
            raise ValueError(f"OCR: неизвестная исходная метка {label}")
        if type(item["continuation"]) is not bool:
            raise ValueError("OCR: continuation должен быть bool")
        condition = item["condition"]
        if not isinstance(condition, str) or not condition.strip() or "\ufffd" in condition:
            raise ValueError(f"OCR: пустое/повреждённое условие {label}")
        if item["continuation"]:
            if label != active:
                raise ValueError(f"OCR: продолжение {label} не связано с предыдущей задачей {active}")
        else:
            if label in seen:
                raise ValueError(f"OCR: повторное начало задачи {label}")
            starts.append(label)
        active = label
        seen.add(label)
        fragments.append({"source_label": label, "original_label": item["source_label"],
                          "condition": condition.strip(), "continuation": item["continuation"]})
    if expected_labels is not None and starts != expected_labels:
        raise ValueError(f"OCR: начала задач страницы {page_num}: {starts}, ожидались {expected_labels}")
    answers = {}
    issues = list(data["issues"])
    if data["answers"] and not has_answer_images:
        raise ValueError("OCR: ответы без изображения опубликованных ответов запрещены")
    for original, answer in data["answers"].items():
        label = normalize_label(original)
        if all_labels and label not in all_labels:
            raise ValueError(f"OCR: ответ неизвестной задачи {label}")
        if label in answers or not isinstance(answer, str):
            raise ValueError(f"OCR: повторный или некорректный ответ {label}")
        if not answer.strip():
            issues.append(f"Опубликованный ответ {label} пустой/не прочитан; требуется проверка")
            continue
        answers[label] = answer.strip()
    return {"page_num": page_num, "tasks": fragments, "answers": answers, "issues": issues}


def _public_page(result):
    """В кэше сохраняется точная схема модели, служебные original_label вычисляются."""
    return {**result, "tasks": [
        {"source_label": t["original_label"], "condition": t["condition"],
         "continuation": t["continuation"]}
        for t in result["tasks"]
    ]}


def assemble_pages(pages, expected_labels):
    """Собрать проверенные страницы в задачи с порядковыми task_num от единицы.

    Страницы должны идти в порядке PDF. Продолжения дописываются к исходной
    source_label с сохранением номеров страниц и всех фрагментов. Повторное
    начало и противоречащие опубликованные ответы отклоняются. Замечания OCR
    и нечитаемые места возвращаются в warnings, без восстановления догадками.
    """
    tasks = {}
    answers, issues = {}, []
    for result in pages:
        page_num = result["page_num"]
        issues.extend(f"Страница {page_num}: {issue}" for issue in result["issues"])
        for fragment in result["tasks"]:
            label = fragment["source_label"]
            if label not in tasks:
                if fragment["continuation"]:
                    raise ValueError(f"Нет начала задачи {label}")
                tasks[label] = {
                    "source_label": label, "original_label": fragment["original_label"],
                    "section": label[0] if label[0].isalpha() else None,
                    "page_numbers": [], "condition": "", "fragments": [],
                }
            elif not fragment["continuation"]:
                raise ValueError(f"Повторное начало задачи {label} на странице {page_num}")
            task = tasks[label]
            if page_num not in task["page_numbers"]:
                task["page_numbers"].append(page_num)
            # Отличающиеся фрагменты всегда сохраняются, даже при одинаковой метке.
            task["condition"] += ("\n" if task["condition"] else "") + fragment["condition"]
            task["fragments"].append({"page_num": page_num, "condition": fragment["condition"]})
            if "неразборчив" in fragment["condition"].lower():
                issues.append(f"Задача {label}: нечитаемый фрагмент")
        for label, answer in result["answers"].items():
            if label in answers and answers[label] != answer:
                raise ValueError(f"Противоречащие опубликованные ответы {label}")
            answers[label] = answer
    if expected_labels and list(tasks) != expected_labels:
        raise ValueError(f"Список задач OCR {list(tasks)} отличается от PDF {expected_labels}")
    if not tasks:
        raise ValueError("OCR не обнаружил ни одной основной задачи")
    result_tasks = [{**task, "task_num": number} for number, task in enumerate(tasks.values(), 1)]
    return {"tasks": result_tasks, "answers": answers, "warnings": issues}


def read_legacy_542(context, sources):
    """Только полный неизменённый Gemini-кэш точного 542, без вызова старого API."""
    if (context.variant_key != "ege_2026_trvar542" or
            context.source_url != "https://alexlarin.net/ege/2026/trvar542.html"):
        return None
    # Старые файлы остаются на месте. Им не приписывается DeepSeek identity.
    from recognizer import aggregate_cache_identity, legacy_cache_identity, read_complete_cache
    legacy_pdf = context.base_dir / "input" / "trvar542.pdf"
    cache = context.base_dir / "input" / "trvar542_conditions_gemini.json"
    if not legacy_pdf.is_file() or file_sha256(legacy_pdf) != file_sha256(sources["pdf_path"]):
        return None
    conditions = read_complete_cache(cache, (aggregate_cache_identity(legacy_pdf), legacy_cache_identity(legacy_pdf)))
    if conditions is None or sources["source_labels"] != [str(n) for n in range(1, 20)]:
        return None
    tasks = []
    for label in sources["source_labels"]:
        pages = [i for i, labels in enumerate(sources["page_labels"], 1) if label in labels]
        tasks.append({"task_num": int(label), "source_label": label, "original_label": label,
                      "section": None, "page_numbers": pages, "condition": conditions[int(label)]})
    return {"tasks": tasks, "answers": {}, "warnings": [],
            "provenance": {"provider": "gemini", "cache": str(cache), "compatibility": "exact_542_pdf_and_legacy_identity"}}


def recognize_variant(context, sources, client, *, cache_dir=None, allow_legacy=True):
    """Распознать один вариант, используя совместимые кэши страниц без API.

    Для каждой страницы без пригодного кэша выполняется один запрос через
    переданный клиент. Опубликованные изображения ответов прикладываются только
    к последней странице. После проверки ответ сохраняется атомарно: ошибка
    следующей страницы не уничтожает уже готовые кэши и прежний общий результат.

    При промахе страницы общий кэш сравнивает хеш фактических сообщений,
    включая PNG страниц и опубликованных ответов. Совпавший ответ заново
    проверяется и сохраняется с identity текущего варианта.

    ``cache_dir`` изолирует новый AI-прогон от рабочих кэшей. Старый проверенный
    кэш Gemini допускается только для точного варианта 542, при allow_legacy
    и без отдельного cache_dir; происхождение такого результата сохраняется.
    """
    if allow_legacy and cache_dir is None:
        legacy = read_legacy_542(context, sources)
        if legacy:
            return legacy
    cache_root = Path(cache_dir) if cache_dir is not None else context.cache_dir
    pdf_path = Path(sources["pdf_path"])
    pdf_hash = file_sha256(pdf_path)
    all_labels = sources["source_labels"]
    answer_images = [Path(p) for p in sources.get("answer_images", [])]
    # Проверенные ручные ответы 542 уже полны; не распознаём их повторно.
    if sources.get("extra_answers"):
        answer_images = []
    results, previous_label, identities, provenance = [], None, [], []
    with pymupdf.open(pdf_path) as document:
        for index, page in enumerate(document):
            page_num = index + 1
            expected = sources["page_labels"][index] if all_labels else None
            attached = answer_images if page_num == len(document) else []
            scheme = render_scheme(page, client.settings.dpi)
            identity = {
                "variant_key": context.variant_key, "source_url": context.source_url,
                "pdf_sha256": pdf_hash, "page_num": page_num, "render": scheme,
                "provider": client.settings.identity("ocr"),
                "prompt_version": OCR_PROMPT_VERSION, "prompt_sha256": fingerprint(PROMPT),
                "schema_version": OCR_SCHEMA_VERSION, "expected_labels": expected,
                "previous_label": previous_label, "all_labels": all_labels,
                "answer_images": [{"name": p.name, "sha256": file_sha256(p)} for p in attached],
            }
            # В длинном варианте последняя страница может содержать только
            # C6, а картинка ответов — C1–C6. Область answers не ограничена
            # expected_labels текущей страницы. Это часть identity запроса.
            answer_scope = [label for label in all_labels
                            if label not in sources.get("html_answers", {})
                            and label not in sources.get("extra_answers", {})]
            separate_answer_scope = _separate_answer_scope(attached, expected, answer_scope)
            if separate_answer_scope:
                identity["answer_scope"] = {"version": 1, "source_labels": answer_scope}
            identities.append(identity)
            path = cache_root / "ocr" / f"page_{page_num:03d}.json"
            cached = read_json(path)
            # Совпадение identity необходимо, но недостаточно: даже готовый
            # JSON кэша проходит те же проверки фрагментов, что и новый ответ.
            data = (ModelResponse(cached["response"], cached.get("provenance"))
                    if isinstance(cached, dict) and compatible_ocr_identity(cached.get("identity"), identity)
                    and isinstance(cached.get("response"), dict) else None)
            if data is not None:
                try:
                    result = validate_page(data, page_num, expected, all_labels, previous_label,
                                           has_answer_images=bool(attached))
                except ValueError:
                    data = None
            if data is not None:
                identities[-1] = cached["identity"]
            if data is None:
                print(f"{context.variant_key}: OCR страницы {page_num}/{len(document)}", flush=True)
                content = _page_content(
                    page, page_num, expected, previous_label, scheme["layout"],
                    list(enumerate(scheme["clips"], 1)), scheme["dpi"],
                    attached, answer_scope, separate_answer_scope,
                )
                messages = [{"role": "user", "content": content}]
                content_identity = {
                    "version": 1, "provider": client.settings.identity("ocr"),
                    "prompt_version": OCR_PROMPT_VERSION, "schema_version": OCR_SCHEMA_VERSION,
                    "render": scheme, "all_labels": all_labels,
                    "messages_sha256": fingerprint(messages),
                }
                content_path = response_cache_path(context, "ocr", content_identity, cache_dir=cache_dir)

                def validate_response(response):
                    return validate_page(response, page_num, expected, all_labels, previous_label,
                                         has_answer_images=bool(attached))

                data = read_response(content_path, content_identity, validate_response,
                                     is_compatible=compatible_ocr_identity)
                from_content_cache = data is not None
                if data is None:
                    groq_split = _groq_split(
                        page, page_num, expected, previous_label, sources, scheme,
                        attached, answer_scope, all_labels,
                    )
                    if groq_split is None:
                        data = client.request_json(messages, stage="ocr", debug_dir=context.debug_dir,
                                                   validate=validate_response)
                    else:
                        data = client.request_json(messages, stage="ocr", debug_dir=context.debug_dir,
                                                   validate=validate_response, groq_split=groq_split)
                result = validate_page(data, page_num, expected, all_labels, previous_label,
                                       has_answer_images=bool(attached))
                # До этой точки неполный или структурно неверный ответ не
                # становится готовой страницей для последующего возобновления.
                actual = response_provenance(data, client.settings.identity("ocr"))
                atomic_json(path, {"identity": identity, "response": _public_page(result), "provenance": actual})
                if not from_content_cache:
                    try:
                        write_response(content_path, content_identity, ModelResponse(_public_page(result), actual))
                    except OSError as error:
                        logging.getLogger(__name__).warning("Общий кэш OCR не записан: %s", error)
            provenance.append({"page_num": page_num, **response_provenance(data, client.settings.identity("ocr"))})
            results.append(result)
            if result["tasks"]:
                previous_label = result["tasks"][-1]["source_label"]
    combined = assemble_pages(results, all_labels)
    # Общий результат заменяется лишь после успешной проверки всех страниц.
    atomic_json(cache_root / "conditions.json", {
        "variant_key": context.variant_key, "source_url": context.source_url,
        "page_identities_sha256": fingerprint(identities), **combined,
    })
    return {**combined, "provenance": pages_provenance(provenance)}
