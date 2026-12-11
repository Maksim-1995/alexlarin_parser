"""Рисунки одного варианта: принадлежность, геометрия PDF и bitmap-маски."""

import math
import json
from pathlib import Path
import re

import pymupdf

from ..io import file_sha256


def load_image_exclusions(context, pdf_path):
    """Прочитать визуально проверенные исключения для точного исходного PDF.

    Исключается XObject целиком во всех размещениях: только фон/декор,
    который проверен на всех страницах. Происхождение остаётся в debug.
    """
    base = getattr(context, "base_dir", None)
    if base is None:
        return None
    path = Path(base) / "harness/image_exclusions" / f"{context.variant_key}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as error:
        raise ValueError("Исключения рисунков: нужен UTF-8 JSON") from error
    if (not isinstance(data, dict)
            or set(data) != {"version", "variant_key", "source_url", "pdf_sha256", "exclusions"}
            or type(data["version"]) is not int or data["version"] != 1
            or data["variant_key"] != context.variant_key
            or data["source_url"] != context.source_url
            or data["pdf_sha256"] != file_sha256(pdf_path)):
        raise ValueError("Исключения рисунков: схема или исходный PDF не совпадают")
    records = data["exclusions"]
    if not isinstance(records, list) or not records:
        raise ValueError("Исключения рисунков: нужен непустой список")
    with pymupdf.open(pdf_path) as document:
        image_xrefs = {item[0] for page in document for item in page.get_images(full=True)}
    seen = set()
    for record in records:
        if (not isinstance(record, dict) or set(record) != {"xref", "reason", "evidence"}
                or type(record["xref"]) is not int or record["xref"] not in image_xrefs
                or record["xref"] in seen
                or not isinstance(record["reason"], str) or not record["reason"].strip()
                or not isinstance(record["evidence"], list) or not record["evidence"]
                or any(not isinstance(item, str) or not item.strip() for item in record["evidence"])):
            raise ValueError("Исключения рисунков: неверная запись или неизвестный/повторный xref")
        seen.add(record["xref"])
    return {"path": str(path), "sha256": file_sha256(path), "records": records}


def _column_starts(anchors, page_width):
    """Границы колонок выводятся из положений меток, а не из номера варианта."""
    groups = []
    tolerance = max(35, page_width * 0.09)
    for x in sorted(anchor["x"] for anchor in anchors):
        if not groups or x - groups[-1] > tolerance:
            groups.append(x)
    return [max(0, x - 16) for x in groups]


def _owner(rect, anchors, tasks, page_number, page_width):
    center_x = (rect.x0 + rect.x1) / 2
    starts = _column_starts(anchors, page_width)
    if not starts:
        # На странице может быть только продолжение условия.
        continued = [task for task in tasks if page_number in task.get("page_numbers", [])
                     and min(task.get("page_numbers") or [page_number]) < page_number]
        return continued[0]["source_label"] if len(continued) == 1 else None
    column = next((i for i in reversed(range(len(starts))) if center_x >= starts[i]), None)
    if column is None:
        return None
    left = starts[column]
    right = starts[column + 1] if column + 1 < len(starts) else page_width
    same_column = [item for item in anchors if left <= item["x"] < right]
    # Высокий график может находиться сбоку сразу от нескольких условий.
    # Его верх, с допуском в две с половиной высоты метки, указывает начало задачи;
    # середина рисунка может уже оказаться рядом со следующей задачей.
    tolerance = max([3, *(2.5 * (item.get("y1", item["y"] + 16) - item["y"]) for item in same_column)])
    above = [item for item in same_column if item["y"] <= rect.y0 + tolerance]
    # У последней задачи продолжение может занимать всю правую колонку:
    # новых меток справа нет, поэтому starts содержит только левую колонку.
    # Рисунок над первым левым условием относится к последней левой задаче.
    if (not above and rect.x0 >= page_width / 2
            and all(item["x"] < page_width / 2 for item in anchors)):
        return max(anchors, key=lambda item: item["y"])["source_label"]
    if above:
        owner = max(above, key=lambda item: item["y"])
        # График сбоку от текста может начинаться ещё у предыдущей задачи.
        # Меняем геометрический выбор только при единственной явной ссылке
        # внутри его высоты и отсутствии такой ссылки у прежнего владельца.
        conditions = {task["source_label"]: task.get("condition", "") for task in tasks}
        reference = re.compile(
            r"на\s+рисунк[еах]|на\s+чертеже|(?:на|по)\s+график[еу]|изображ[её]н.{0,30}график",
            re.IGNORECASE,
        )
        if not reference.search(conditions.get(owner["source_label"], "")):
            candidates = [item for item in same_column
                          if owner["y"] < item["y"] < rect.y1
                          and reference.search(conditions.get(item["source_label"], ""))]
            if len(candidates) == 1:
                return candidates[0]["source_label"]
            # Геометрический рисунок иногда поднят до строки предыдущего
            # уравнения, а текст геометрии не содержит слов «на рисунке».
            # Перенос разрешён лишь от явного вычисления к единственной
            # геометрической задаче внутри высоты рисунка.
            calculation = re.compile(r"значение выражения|корень уравнения|решите уравнение", re.I)
            geometry = re.compile(r"окружност|круг|касательн|треугольник|трапеци|многогранник|пирамид|призм", re.I)
            if calculation.search(conditions.get(owner["source_label"], "")):
                candidates = [item for item in same_column
                              if owner["y"] < item["y"] < rect.y1
                              and geometry.search(conditions.get(item["source_label"], ""))]
                if len(candidates) == 1:
                    return candidates[0]["source_label"]
        return owner["source_label"]
    # Продолжение задачи может начинаться с рисунка в соседней колонке
    # перед первой новой меткой. Это всё ещё та же задача.
    if column > 0:
        previous = [item for item in anchors if item["x"] < left]
        if previous:
            previous_starts = starts[:column]
            last_start = previous_starts[-1]
            return max((item for item in previous if item["x"] >= last_start),
                       key=lambda item: item["y"])["source_label"]
    continued = [task for task in tasks if page_number in task.get("page_numbers", [])
                 and min(task.get("page_numbers") or [page_number]) < page_number]
    if len(continued) == 1 and column == 0:
        return continued[0]["source_label"]
    return None


def _page_positions(page, page_number, positions):
    if positions is None:
        from ..sources.parsing import task_positions
        return task_positions(page)
    if isinstance(positions, dict):
        return positions.get(page_number, [])
    return positions[page_number - 1]


def _vector_rects(page):
    """Найти связанные векторные контуры, отсеяв текст и простые рамки.

    Заливные контуры обычно являются водяными знаками и глифами; их не
    превращаем в рисунки. Короткие линии дробей и корней отсеиваются по
    размеру. Растровые рисунки обрабатываются независимо.
    """
    drawings = [item for item in page.get_drawings()
                if item.get("type") in {"s", "fs"}
                and not (len(item["items"]) == 1 and item["items"][0][0] == "re")]
    if not drawings:
        return []
    groups = page.cluster_drawings(drawings=drawings, x_tolerance=4, y_tolerance=4)
    result = []
    for rect in groups:
        if rect.width < 35 or rect.height < 45:
            continue
        members = [item for item in drawings if (item["rect"] + (-1, -1, 1, 1)).intersects(rect)]
        segments = sum(len(item["items"]) for item in members)
        # Табличные сетки, дробные черты, скобки и даже высокий корень
        # образуют связные контуры. У них нет протяжённых диагоналей или
        # широких кривых, характерных для геометрии и графиков.
        graphic_stroke = False
        for member in members:
            for item in member["items"]:
                if item[0] == "l":
                    graphic_stroke |= abs(item[1].x - item[2].x) >= 15 and abs(item[1].y - item[2].y) >= 15
                elif item[0] == "c":
                    xs, ys = [point.x for point in item[1:]], [point.y for point in item[1:]]
                    graphic_stroke |= max(xs) - min(xs) >= 20 and max(ys) - min(ys) >= 20
        if segments >= 3 and graphic_stroke:
            result.append(rect)
    return result


def _image_placement_identity(xref, soft_mask, width, height, matrix):
    """Отличить ориентации одного XObject без зависимости от его положения.

    У обычного рисунка сохраняются исходные байты. Поворот, отражение,
    существенное растяжение и soft mask требуют отдельного рендера. Масштаб
    и перенос сами по себе не создают ещё один файл одинакового рисунка.
    """
    a, b, c, d, _, _ = matrix
    horizontal, vertical = math.hypot(a, b), math.hypot(c, d)
    if horizontal <= 0 or vertical <= 0 or abs(a * d - b * c) < 1e-9:
        raise ValueError(f"Вырожденная матрица рисунка xref={xref}")
    ordinary = (not soft_mask and a > 0 and d > 0 and abs(b) < 1e-6 and abs(c) < 1e-6
                and math.isclose(horizontal / width, vertical / height, rel_tol=0.02))
    if ordinary:
        return xref, "original"
    return xref, soft_mask, tuple(round(value / horizontal, 7) for value in (a, b, c, d))


def _render_image_placement(document, xref, soft_mask, width, height, matrix):
    """Отрисовать только bitmap с его маской и матрицей, без текста PDF.

    Отдельная страница содержит ровно один XObject. Его PDF-матрица
    воспроизводит итоговую геометрию после page.rotation_matrix, включая
    отражения и наклон. Это не снимок области условия или водяного знака.
    """
    pixmap = pymupdf.Pixmap(document, xref)
    if pixmap.colorspace is not None and pixmap.colorspace.n != 3:
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pixmap)
    if soft_mask:
        if pixmap.alpha:
            pixmap = pymupdf.Pixmap(pixmap, 0)
        pixmap = pymupdf.Pixmap(pixmap, pymupdf.Pixmap(document, soft_mask))
    png = pixmap.tobytes("png")
    bounds = pymupdf.Rect(0, 0, 1, 1) * matrix
    a, b, c, d, e, f = matrix
    e, f = e - bounds.x0, f - bounds.y0
    # get_image_rects описывает изображение сверху вниз. В content stream
    # PDF ось y направлена вверх, поэтому обе системы координат согласуются
    # явно, без угадывания угла по ширине и высоте картинки.
    pdf_matrix = (a, -b, -c, d, e + c, bounds.height - f - d)
    density = max(width / math.hypot(a, b), height / math.hypot(c, d))
    with pymupdf.open() as isolated:
        page = isolated.new_page(width=bounds.width, height=bounds.height)
        page.insert_image(page.rect, stream=png, keep_proportion=False)
        resource_name = page.get_images(full=True)[0][7]
        # PDF number syntax, в отличие от Python, не допускает экспоненту e-10.
        coefficients = " ".join(f"{value:.10f}" for value in pdf_matrix)
        isolated.update_stream(page.get_contents()[0],
                               f"q\n{coefficients} cm\n/{resource_name} Do\nQ\n".encode("ascii"))
        rendered = page.get_pixmap(matrix=pymupdf.Matrix(density, density),
                                   colorspace=pymupdf.csRGB, alpha=False)
        return {"ext": "png", "image": rendered.tobytes("png")}


def extract_variant_images(pdf_path, tasks, images_dir, *, positions=None, excluded_xrefs=()):
    """Сохранить рисунки с явной привязкой к source_label данного варианта."""
    images_dir = Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    by_label = {task["source_label"]: [] for task in tasks}
    task_pages = {task["source_label"]: set(task.get("page_numbers") or ()) for task in tasks}
    warnings, manifest, saved, placement_counts = [], [], {}, {}
    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, 1):
            anchors = _page_positions(page, page_number, positions)
            # Геометрическое обозначение B1 внутри B9 может оказаться первым
            # словом PDF text block. OCR уже установил реальные страницы B1:
            # такая внутренняя надпись не должна создавать новую колонку.
            # У настоящего продолжения текущая страница есть в page_numbers.
            anchors = [anchor for anchor in anchors if anchor["source_label"] in by_label
                       and (not task_pages[anchor["source_label"]]
                            or page_number in task_pages[anchor["source_label"]])]
            embedded_rects = []
            # Один xref может иметь несколько ресурсных имён на странице.
            # get_image_rects уже перечисляет все его реальные размещения.
            for item in {item[0]: item for item in page.get_images(full=True)}.values():
                xref, soft_mask, width, height = item[:4]
                if xref in excluded_xrefs:
                    continue
                for source_rect, source_matrix in page.get_image_rects(xref, transform=True):
                    rect = source_rect * page.rotation_matrix
                    if rect.width < 12 or rect.height < 12:
                        continue
                    if rect.get_area() > page.rect.get_area() * 0.75:
                        warnings.append(f"Страница {page_number}: скан страницы требует отдельной проверки рисунков")
                        continue
                    if rect.y0 >= page.rect.height - 18:
                        continue
                    label = _owner(rect, anchors, tasks, page_number, page.rect.width)
                    if label not in by_label:
                        continue
                    matrix = source_matrix * page.rotation_matrix
                    identity = _image_placement_identity(xref, soft_mask, width, height, matrix)
                    if identity not in saved:
                        image = (document.extract_image(xref) if identity[1] == "original" else
                                 _render_image_placement(document, xref, soft_mask, width, height, matrix))
                        placement_counts[xref] = placement_counts.get(xref, 0) + 1
                        suffix = "" if placement_counts[xref] == 1 else f"_placement{placement_counts[xref]}"
                        name = f"image_{xref}{suffix}.{image['ext']}"
                        (images_dir / name).write_bytes(image["image"])
                        saved[identity] = name
                    name = saved[identity]
                    if name not in by_label[label]:
                        by_label[label].append(name)
                    embedded_rects.append(rect)
                    manifest.append({"source_label": label, "page_number": page_number,
                                     "image_name": name, "rect": list(rect), "kind": "embedded",
                                     "placement_matrix": list(matrix), "soft_mask": soft_mask,
                                     "rendered_placement": identity[1] != "original"})

            for index, source_rect in enumerate(_vector_rects(page), 1):
                rect = source_rect * page.rotation_matrix
                if any((existing + (-3, -3, 3, 3)).contains(rect) for existing in embedded_rects):
                    continue
                label = _owner(rect, anchors, tasks, page_number, page.rect.width)
                if label not in by_label or rect.y0 >= page.rect.height - 18:
                    continue
                # Поля дают место обозначениям у вершин, но не всему условию.
                clip = (rect + (-12, -12, 12, 12)) & page.rect
                name = f"figure_p{page_number:02d}_{index:02d}.png"
                page.get_pixmap(dpi=200, clip=clip, alpha=False).save(images_dir / name)
                by_label[label].append(name)
                manifest.append({"source_label": label, "page_number": page_number,
                                 "image_name": name, "rect": list(clip), "kind": "vector"})
                warnings.append(f"{label}, страница {page_number}: проверьте границы векторного рисунка {name}")
    # XObject перечисляются в порядке ресурсов/потока, а не чтения. Для рисунка
    # из нескольких частей (например, горизонтальных полос графика) порядок
    # файлов в image_name должен повторять видимое расположение: сверху вниз,
    # затем слева направо. Одинаковые имена внутри задачи уже удалены.
    placement_order = {}
    for item in manifest:
        placement_order.setdefault(
            (item["source_label"], item["image_name"]),
            (item["page_number"], item["rect"][1], item["rect"][0]),
        )
    for label, names in by_label.items():
        names.sort(key=lambda name: placement_order.get((label, name), (0, 0, 0)))
    return by_label, warnings, manifest
