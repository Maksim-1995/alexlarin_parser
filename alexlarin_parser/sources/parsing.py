"""Разбор и проверка содержимого HTML, PDF, JS и изображений без загрузки.

Здесь нормализуются исходные метки и видимые координаты. Модуль проверяет
содержимое конкретного варианта, но не управляет манифестом или кэшами.
"""

from collections import Counter
from hashlib import sha256
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import unquote, urljoin, urlsplit

import jsbeautifier
from jsbeautifier.unpackers import packer, UnpackingError
import pymupdf

from ..context import _canonical_url


LABEL_RE = re.compile(r"^([BВCС]?)[ \t]*(\d+)[.)]?$", re.I)

# Подтверждённые оригинальным сайтом опечатки года в шапке PDF.
# Страницы ege/2015/trvar81.html и trvar82.html озаглавлены «ЕГЭ - 2015»,
# ссылаются на единственный PDF с верным номером варианта, но в шапке и
# копирайте PDF напечатан 2014 год (в серии 2015 нумерация начинается с 81).
# Принимаем такое расхождение только для точных байтов подтверждённого PDF.
PDF_YEAR_ERRATA = {
    "https://alexlarin.net/ege/2015/trvar81.html": {
        "variant_key": "ege_2015_trvar81",
        "pdf_sha256": "ad8c585625c71af22e20f2428d7c268483326af0889909faeff86fcb97fbe02f",
        "printed_year": 2014,
    },
    "https://alexlarin.net/ege/2015/trvar82.html": {
        "variant_key": "ege_2015_trvar82",
        "pdf_sha256": "717ceac818da6ab6d7eefeba0434b372ad7755a84907fce9c98d3292890dc558",
        "printed_year": 2014,
    },
    # Серия 2020: страницы каталога и PDF подтверждают номер варианта,
    # но в шапке PDF напечатан 2019 год. Хеши сверены с оригиналами сайта.
    **{
        f"https://alexlarin.net/ege/2020/trvar{number}.html": {
            "variant_key": f"ege_2020_trvar{number}",
            "pdf_sha256": digest,
            "printed_year": 2019,
        }
        for number, digest in {
            281: "3cde297ca33f5ed49358194c95cbef510438b61808b88899a6cf58c7b35fd35d",
            282: "ed799724f0cc99d7c1d76066568200f6ed88bc28b05ae529f977eb8ad3b32f97",
            283: "f410fb632a1125827649cba57e93e371c6a4693c1694a8efc7bbec064918bee9",
            284: "52ddfb7ced85ea9e5a755106d45d96d9583ef263c1d9fee16bb483ccbf609d36",
            285: "49cda671aa83911cb41de8f2f5f00a8b9c3eaf9084ab09cb1b6affd7328ccad3",
            286: "b75b2b146b1fb620c88616f870c1dafd1cf86b472395963290d435c48ac432f0",
            287: "7ac203c06e5188b43d259e02be6a03d2f6246bbf5fde470ed875f47ce32aac05",
            288: "85117f71eb8a404afc6008ff1ff371af0616566f31fcf05d09541cf4e1740cfe",
            289: "17b4849264287301cd8b45dd5b0ee7cd32fdaeff330867a71b56372b47d7574f",
            290: "882db9559602bd4da761b1496de3ab86d35c5f0bbeed4c80aa2f1b526b68205a",
            291: "362e6e074a81e3751511c4259eafbabc44b8e4882b268c2d448940ce19ea2dc0",
            292: "1723547e0f2f646ff891c587a1783c299c49ba4031bf55668edf1a1d0049d978",
            293: "2979929d872759c063660564545ea0173fe8f784085f428b41c9c34c97b59399",
            294: "d9c3689c55d52a5d81b71dac81682ea379b445c9ebc42d123fb2887771de5787",
        }.items()
    },
    # Серия 2026: страница и PDF озаглавлены 522, но в шапке напечатан
    # 2025 год и двойной номер 522/122. PDF создан в декабре 2025 года.
    "https://alexlarin.net/ege/2026/trvar522.html": {
        "variant_key": "ege_2026_trvar522",
        "pdf_sha256": "a74399589e14f1cad31412ddd9eb76670f35271975e4244381109d8717cd3b96",
        "printed_year": 2025,
    },
}


def normalize_label(label):
    """B/В и C/С — явные визуальные эквиваленты, остальные буквы запрещены."""
    if not isinstance(label, str):
        raise ValueError(f"Метка задачи должна быть строкой: {label!r}")
    match = LABEL_RE.fullmatch(label.strip())
    if not match or int(match[2]) <= 0:
        raise ValueError(f"Некорректная метка основной задачи: {label!r}")
    letter = match[1].upper().translate(str.maketrans({"В": "B", "С": "C"}))
    return f"{letter}{int(match[2])}"


def decode_html(data):
    """Декодировать сохранённый UTF-8 HTML или старую страницу Windows-1251."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("windows-1251")


class SourceHTMLParser(HTMLParser):
    """Ссылки и строки таблиц, включая вложенные таблицы старых страниц."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links = []
        self.rows = []
        self._tables = []
        self._title_depth = 0
        self.title_parts = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "title":
            self._title_depth += 1
        if tag in {"a", "object", "script", "img"}:
            source = attrs.get({"a": "href", "object": "data", "script": "src", "img": "src"}[tag])
            if source:
                self.links.append((tag, source))
        if tag == "table":
            self._tables.append({"row": None, "cell": None})
        elif tag == "tr" and self._tables:
            self._tables[-1].update(row=[], cell=None)
        elif tag in {"td", "th"} and self._tables:
            self._tables[-1]["cell"] = []
        elif tag == "br" and self._tables and self._tables[-1]["cell"] is not None:
            self._tables[-1]["cell"].append(" ")

    def handle_endtag(self, tag):
        if tag == "title":
            self._title_depth = max(0, self._title_depth - 1)
        if tag in {"td", "th"} and self._tables:
            table = self._tables[-1]
            if table["row"] is not None and table["cell"] is not None:
                table["row"].append("".join(table["cell"]))
            table["cell"] = None
        elif tag == "tr" and self._tables:
            table = self._tables[-1]
            if table["row"]:
                self.rows.append(table["row"])
            table.update(row=None, cell=None)
        elif tag == "table" and self._tables:
            self._tables.pop()

    def handle_data(self, data):
        if self._title_depth:
            self.title_parts.append(data)
        if self._tables and self._tables[-1]["cell"] is not None:
            self._tables[-1]["cell"].append(data)

    @property
    def title(self):
        """Вернуть заголовок страницы с нормализованными пробелами."""
        return " ".join("".join(self.title_parts).split())


def parse_variant_html(data, context):
    """Проверить номер/год HTML и извлечь ссылки и ответы таблиц B/C.

    Принимаются только ресурсы того же кода в каталоге текущей страницы.
    Ответы сохраняются строками; исходные буквенные метки возвращаются
    отдельно от канонических ключей B/C для последующей проверки.
    """
    if not data.strip() or b"<" not in data:
        raise ValueError("Пустой исходник HTML")
    parser = SourceHTMLParser()
    parser.feed(decode_html(data))
    number = re.search(r"Тренировочный\s+вариант\s*№\s*(\d+)", parser.title, re.I)
    if not number or int(number[1]) != context.number:
        raise ValueError("HTML относится к другому варианту или является страницей ошибки")
    warnings = []
    if not re.search(rf"\b{context.year}\b", parser.title):
        title_year = re.search(r"\b(20\d\d)\b", parser.title)
        if not title_year:
            raise ValueError("Год HTML не соответствует исходной ссылке")
        # Устаревший год в title — метаданные страницы. Документ всё равно
        # подтверждается строгой проверкой PDF ниже; расхождение фиксируем.
        warnings.append(f"Год в заголовке HTML ({title_year[1]}) не совпадает "
                        f"с годом исходной ссылки ({context.year})")
    resources = {"pdf": [], "js": [], "images": []}
    page_parent = Path(urlsplit(context.source_url).path).parent
    for tag, href in parser.links:
        try:
            url = _canonical_url(urljoin(context.source_url, unescape(href)))
        except ValueError:
            continue
        path = Path(unquote(urlsplit(url).path))
        # Объявления, эмблемы и картинки соседнего варианта не являются ответами.
        # Единственный PDF с числовым суффиксом (trvar309_1.pdf) принимается
        # только вместе с проверкой содержимого и при отсутствии альтернативы.
        same_code = path.stem == context.code or re.fullmatch(
            re.escape(context.code) + r"_\d+", path.stem)
        if path.parent != page_parent or not same_code:
            continue
        if path.suffix.lower() == ".pdf" and tag in {"a", "object"}:
            resources["pdf"].append(url)
        elif path.suffix.lower() == ".js" and tag == "script":
            resources["js"].append(url)
        elif path.suffix.lower() in {".png", ".jpg", ".jpeg"} and tag in {"img", "a"}:
            resources["images"].append(url)
    for key in resources:
        resources[key] = list(dict.fromkeys(resources[key]))
    if len(resources["pdf"]) != 1:
        raise ValueError("В HTML нет однозначной ссылки на PDF текущего варианта")
    answers = {}
    answer_labels = {}
    for row in parser.rows:
        if len(row) != 2:
            continue
        original = " ".join(row[0].split())
        try:
            label = normalize_label(original)
        except ValueError:
            continue
        # Числа в рекламных и версточных таблицах не считаются ответами.
        if not label.startswith(("B", "C")):
            continue
        answer = " ".join(row[1].split())
        if not answer:
            continue
        if label in answers:
            raise ValueError(f"Неоднозначный HTML-ответ {label}")
        answers[label] = answer
        answer_labels[label] = original
    return {"title": parser.title, "resources": resources, "answers": answers,
            "answer_labels": answer_labels, "warnings": warnings}


def _span_styles(page):
    """Вернуть прямоугольники и полужирность span'ов страницы."""
    data = page.get_text("dict")
    if not isinstance(data, dict):
        return []
    spans = []
    for block in data.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                font = span.get("font", "")
                bold = bool(span.get("flags", 0) & 16) or "bold" in font.lower()
                spans.append((pymupdf.Rect(span["bbox"]), bold))
    return spans


def _word_is_bold(rect, spans):
    """Проверить, что слово набрано полужирным span'ом."""
    if not spans:
        return True
    best_area = 0.0
    is_bold = True
    for span_rect, bold in spans:
        intersection = span_rect & rect
        area = 0.0 if intersection.is_empty else intersection.get_area()
        if area > best_area:
            best_area, is_bold = area, bold
    return is_bold


def task_positions(page):
    """Найти основные метки PDF и их координаты на отображаемой странице.

    Возвращает каноническую и исходную метки с x/y/x1/y1 после поворота PDF.
    Порядок соответствует меткам задач, а не порядку PDF text stream.
    Подпункты А), Б), В) без числа основными задачами не считаются.
    """
    positions = []
    span_styles = _span_styles(page)
    words = page.get_text("words")
    raw_words = [pymupdf.Rect(*word[:4]) for word in words]
    visible_words = [rect * page.rotation_matrix for rect in raw_words]
    whole_labels = [visible_words[index] for index, word in enumerate(words)
                    if word[7] == 0 and re.fullmatch(r"[BВCС]\d+[.)]?", word[4], re.I)]
    # Опорную высоту цифровых меток определяем по меткам с точкой, а не по
    # всем числам страницы: в условиях много цифр другим шрифтом.
    dotted_numeric = [visible_words[index] for index, word in enumerate(words)
                      if word[7] == 0 and re.fullmatch(r"\d+\.", word[4])]
    numeric_heights = Counter(round(rect.height, 1) for rect in dotted_numeric)
    numeric_label_height = numeric_heights.most_common(1)[0][0] if numeric_heights else None
    numeric_columns = [rect.x0 for rect in dotted_numeric
                       if numeric_label_height is not None
                       and abs(rect.height - numeric_label_height) <= .15 * numeric_label_height]
    label_columns = [rect.x0 for rect in whole_labels] + numeric_columns
    split_neighbors = {}
    for index, word in enumerate(words):
        if word[7] != 0 or word[4].upper() not in {"B", "В", "C", "С"}:
            continue
        anchor = visible_words[index]
        # Цифра раздельной метки должна начинать отдельный text block/строку
        # (word_num == 0), иначе «с 30 апреля» или «В 2030 году» склеятся в метку.
        neighbors = [j for j, other in enumerate(words)
                     if other[7] == 0
                     and re.fullmatch(r"\d+[.)]?", other[4])
                     and -1 <= visible_words[j].x0 - anchor.x1 <= 4
                     and abs((visible_words[j].y0 + visible_words[j].y1)
                             - (anchor.y0 + anchor.y1)) <= 4]
        if len(neighbors) == 1 and _word_is_bold(raw_words[index], span_styles):
            split_neighbors[index] = neighbors[0]
    # В части PDF метка 13., 15., 18. разбита на отдельные слова «1» и «3.».
    # Склеиваем только соседние полужирные фрагменты меточной высоты с точкой:
    # иначе «1» и «3.» становятся ложными задачами 1 и 3, а 13 теряется.
    numeric_splits = {}
    split_numeric_tails = set()
    for index, word in enumerate(words):
        if (word[7] != 0 or not re.fullmatch(r"\d+", word[4])
                or numeric_label_height is None
                or abs(visible_words[index].height - numeric_label_height)
                > .05 * numeric_label_height
                or not _word_is_bold(raw_words[index], span_styles)):
            continue
        anchor = visible_words[index]
        tails = [j for j, other in enumerate(words)
                 if other[7] == 0
                 and re.fullmatch(r"\d+\.", other[4])
                 and -1 <= visible_words[j].x0 - anchor.x1 <= 2
                 and abs((visible_words[j].y0 + visible_words[j].y1)
                         - (anchor.y0 + anchor.y1)) <= 4
                 and abs(visible_words[j].height - anchor.height)
                 <= .05 * numeric_label_height
                 and _word_is_bold(raw_words[j], span_styles)]
        if tails:
            numeric_splits[index] = tails[0]
            split_numeric_tails.update(tails)
    # Целые метки могут быть только в правой колонке, а все метки левой —
    # раздельными. Подтверждаем новую линию начал повторяющимися крупными
    # метками: обычные фразы «В 2008 году» имеют размер шрифта условия.
    if whole_labels:
        label_height = max(rect.height for rect in whole_labels)
        large_anchors = [visible_words[i] for i in split_neighbors
                         if visible_words[i].height >= .9 * label_height]
        label_columns.extend(anchor.x0 for anchor in large_anchors if any(
            abs(other.x0 - anchor.x0) <= 6
            and abs(other.y0 - anchor.y0) > 2 * label_height
            for other in large_anchors
        ))
    for index, word in enumerate(words):
        x0, y0, x1, y1, value, block, line, word_num = word
        if word_num != 0 or index in split_numeric_tails:
            continue
        candidate = value
        # В части старых PDF метка и первое русское слово слиты в один word
        # (например B13Первая), хотя визуально разделены расстоянием.
        fused = re.match(r"^([BВCС]\d+)(?=[А-ЯЁ])", value, re.I)
        if fused:
            candidate = fused[1]
        if value.upper() in {"B", "В", "C", "С"}:
            # Буква B и цифра 8 могут лежать в разных PDF text blocks.
            # Сопоставляем только непосредственно соседние видимые глифы
            # на одной базовой линии, а не произвольную цифру из text stream.
            anchor = visible_words[index]
            # Фраза «В 2008 году» тоже содержит соседние букву и цифры.
            # При известных целых метках раздельная метка должна находиться
            # на той же линии начал задач, а не внутри текста условия.
            if label_columns and not any(abs(anchor.x0 - x) <= 6 for x in label_columns):
                continue
            if index in split_neighbors:
                other = words[split_neighbors[index]]
                candidate += other[4]
                joined = pymupdf.Rect(x0, y0, x1, y1) | pymupdf.Rect(*other[:4])
                x0, y0, x1, y1 = joined
        elif index in numeric_splits:
            other = words[numeric_splits[index]]
            candidate += other[4]
            joined = pymupdf.Rect(x0, y0, x1, y1) | pymupdf.Rect(*other[:4])
            x0, y0, x1, y1 = joined
        # Современная цифровая метка должна иметь точку; голая цифра
        # допускается только в подтверждённой колонке меток полужирным
        # шрифтом с той же высотой (встречается в PDF №99, где точка
        # потеряна в текстовом слое).
        is_letter_label = candidate[:1].upper() in {"B", "В", "C", "С"}
        if not is_letter_label:
            height_ok = (
                numeric_label_height is not None
                and abs(visible_words[index].height - numeric_label_height)
                <= .15 * numeric_label_height
            )
            if re.fullmatch(r"\d+\.", candidate):
                accepted = (height_ok
                            and _word_is_bold(raw_words[index], span_styles))
            else:
                accepted = (
                    height_ok
                    and re.fullmatch(r"\d+", candidate) is not None
                    and abs(visible_words[index].height - numeric_label_height)
                    <= .05 * numeric_label_height
                    and _word_is_bold(raw_words[index], span_styles)
                    and any(abs(visible_words[index].x0 - x) <= 6
                            for x in numeric_columns)
                )
            if not accepted:
                continue
        try:
            label = normalize_label(candidate)
        except ValueError:
            continue
        # get_text/get_image_rects возвращают координаты до /Rotate, а
        # page.rect и OCR-рендер уже учитывают поворот старых PDF на 90°.
        rect = pymupdf.Rect(x0, y0, x1, y1) * page.rotation_matrix
        positions.append({"source_label": label, "original_label": candidate,
                          "x": rect.x0, "y": rect.y0, "x1": rect.x1, "y1": rect.y1})
    if any(p["source_label"][0] in {"B", "C"} for p in positions):
        # В формате B/C цифра «1.» или «729.» внутри формулы не является
        # ещё одной основной задачей цифрового формата.
        positions = [p for p in positions if p["source_label"][0] in {"B", "C"}]
        # Вершина C₁ может начинать отдельный text block на линии меток,
        # но оставаться частью строки условия. Отбрасываем маленький глиф
        # только рядом с более крупной меткой в начале условия (включая /Rotate).
        positions = [p for p in positions if not any(
            other is not p
            and abs(other["x"] - p["x"]) <= 6
            and 0 <= p["y"] - other["y"] <= 2 * (other["y1"] - other["y"])
            and p["y1"] - p["y"] < 0.75 * (other["y1"] - other["y"])
            for other in positions
        )]
    # Порядок объектов content stream старых PDF не равен порядку чтения:
    # например C5 может быть записана перед B12. Канонические метки задают
    # стабильный порядок основных задач независимо от внутренней записи PDF.
    def label_order(position):
        label = position["source_label"]
        match = re.fullmatch(r"([BC]?)(\d+)", label)
        return ({"": 0, "B": 1, "C": 2}[match[1]], int(match[2]))
    return sorted(positions, key=label_order)


def inspect_pdf(data, context):
    """Проверить PDF и собрать метки, страницы и геометрию для OCR/рисунков.

    Количество задач определяется метками, а не вступительной инструкцией.
    ``page_labels`` содержит только первые появления задач; повторная метка
    продолжения остаётся в ``page_positions``. Недостаток текстового слоя
    возвращается предупреждением и требует последующей проверки по изображению.
    """
    if not data.startswith(b"%PDF-"):
        raise ValueError("Файл не похож на PDF")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            if not len(document):
                raise ValueError("PDF не содержит страниц")
            texts = [page.get_text() for page in document]
            text = "\n".join(texts)
            # В части PDF напечатана подтверждённая пара «№85/485».
            # Ожидаемый номер должен входить именно в пару из заголовка,
            # а не встречаться где-то среди чисел условий задач.
            number = re.search(r"(?:Тренировочный\s+)?вариант\s*№\s*(\d+)(?:\s*/\s*(\d+))?", text, re.I)
            if number and context.number not in {int(value) for value in number.groups() if value}:
                raise ValueError("PDF относится к другому варианту")
            # В старых PDF диапазон 2012‐2013 напечатан с U+2010, а не
            # ASCII-дефисом. Разделитель нормализуем только в поиске года:
            # иначе первая половина диапазона ошибочно считается годом ЕГЭ.
            year = re.search(r"(?:экзамен[,\s]+|ЕГЭ\s*[-–]?\s*)(20\d\d)(?:\s*[-‐‑‒–—−]\s*(20\d\d))?", text, re.I)
            exam_year = int(year[2] or year[1]) if year else None
            year_warning = None
            if year and exam_year != context.year:
                errata = PDF_YEAR_ERRATA.get(context.source_url)
                if not (errata
                        and errata["variant_key"] == context.variant_key
                        and errata["printed_year"] == exam_year
                        and errata["pdf_sha256"] == sha256(data).hexdigest()):
                    raise ValueError("PDF относится к другому году")
                year_warning = (f"В шапке подтверждённого PDF напечатан {exam_year} год "
                                f"вместо {context.year}; документ сверен по URL и SHA-256")
            page_positions = [task_positions(page) for page in document]
            page_dimensions = [{"width": page.rect.width, "height": page.rect.height} for page in document]
            printed_labels = [[position["source_label"] for position in positions] for positions in page_positions]
            seen_labels = set()
            page_labels = []
            for printed in printed_labels:
                starts = []
                for label in printed:
                    if label not in seen_labels:
                        starts.append(label)
                        seen_labels.add(label)
                page_labels.append(starts)
    except (RuntimeError, pymupdf.FileDataError) as error:
        raise ValueError("Не удалось прочитать PDF") from error
    labels = []
    for page in page_labels:
        for label in page:
            if label not in labels:
                labels.append(label)
    # Порядковая нумерация определяется фактическими метками, а не инструкцией.
    def order(label):
        match = re.fullmatch(r"([BC]?)(\d+)", label)
        return ({"": 0, "B": 1, "C": 2}[match[1]], int(match[2]))
    labels.sort(key=order)
    warnings = []
    if year_warning:
        warnings.append(year_warning)
    if not number:
        warnings.append("В текстовом слое PDF не подтверждён номер: нужна визуальная проверка")
    if not year:
        warnings.append("В текстовом слое PDF не подтверждён год: нужна визуальная проверка")
    if not labels:
        warnings.append("В текстовом слое PDF не найдены основные метки; определить по OCR")
    for section in ("", "B", "C"):
        numbers = [int(label[len(section):]) for label in labels if re.fullmatch(section + r"\d+", label)]
        if numbers and sorted(numbers) != list(range(1, max(numbers) + 1)):
            warnings.append(f"В текстовом слое пропуски меток части {section or 'числовой'}: {sorted(numbers)}; проверить по изображению")
    return {"page_count": len(texts), "page_labels": page_labels, "source_labels": labels,
            "page_positions": page_positions, "page_dimensions": page_dimensions,
            "pdf_text": text, "warnings": warnings}


def validate_image(data):
    """Проверить сигнатуру и декодирование PNG/JPEG, вернув исходные байты."""
    if not (data.startswith(b"\x89PNG\r\n\x1a\n") or data.startswith(b"\xff\xd8\xff")):
        raise ValueError("Файл не похож на PNG/JPEG опубликованных ответов")
    try:
        pixmap = pymupdf.Pixmap(data)
        if pixmap.width <= 0 or pixmap.height <= 0:
            raise ValueError("Пустое изображение")
    except (RuntimeError, ValueError) as error:
        raise ValueError("Не удалось декодировать изображение ответов") from error
    return data


def parse_script_answers(data):
    """Распаковать JS и прочитать опубликованные ответы T<n> строками.

    Число ответов не фиксируется: оно зависит от формата варианта.
    Пустой разбор и повторяющиеся метки отклоняются без угадывания ответов.
    """
    try:
        text = data.decode("utf-16") if data.startswith((b"\xff\xfe", b"\xfe\xff")) else data.decode("utf-8-sig")
        if packer.detect(text):
            text = packer.unpack(text)
        text = jsbeautifier.beautify(text)
        matches = re.findall(r'getElementById\(\s*["\']T(\d+)["\']\s*\)\.value\s*=\s*["\']([^"\']+)["\']', text)
    except (UnicodeError, RuntimeError, ValueError, IndexError, UnpackingError) as error:
        raise ValueError("Невозможно разобрать JS ответов") from error
    if not matches:
        raise ValueError("В JS нет опубликованных ответов")
    result = {}
    for label, value in matches:
        label = normalize_label(label)
        if label in result:
            raise ValueError(f"Повтор ответа {label} в JS")
        result[label] = value
    return result
