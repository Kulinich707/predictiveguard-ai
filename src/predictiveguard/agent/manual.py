import re
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile, ZipFile

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
from pypdf import PdfReader
from pypdf.errors import PdfReadError

MAX_UPLOAD_BYTES = 24 * 1024 * 1024
MAX_TEXT_CHARS = 1_500_000
MAX_PDF_PAGES = 600
MAX_PAGE_STREAM_BYTES = 6 * 1024 * 1024
PASSAGE_CHARS = 600
SOURCE_LIMIT = 4
WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
WORDS = re.compile(r"[a-zа-яё]+[0-9][a-zа-яё0-9]*|[0-9]{3,}|[a-zа-яё]{3,}")
INDEX_MARKERS = re.compile(r"(?:\.\s*){4,}|#\d+|\b[gm]\d{2,3}\b")
STOPWORDS = set(
    "как что где если при для это чем мне него какой какие можно там так тогда часто этим "
    "the and for what how with from this that should about".split()
)

ASSEMBLY_QUERY = (
    "детал",
    "состоит",
    "устройств",
    "состав",
    "компонент",
    "parts",
    "components",
    "assembly",
)
TOOLING_QUERY = ("инструмент", "держател", "оправк", "tool holder", "toolholder", "tooling")
TOOL_ASSEMBLY_TERMS = (
    "tool holder assembly",
    "toolholder",
    "pull stud",
    "retention knob",
    "endmill",
    "end mill",
    "tool holder taper",
    "держатель инструмента",
    "тянущий болт",
    "штревель",
)
HEAD_QUERY = ("шпиндел", "spindle", "rotary head", "milling head", "angle head")
HEAD_TERMS = (
    "spindle head assembly",
    "spindle head",
    "spindle assembly",
    "rotary head",
    "rotary unit",
    "right-angle head",
    "шпиндельная головка",
    "шпиндельный узел",
    "поворотная головка",
)

TOPICS = (
    (
        ("сож", "охлаждающ", "концентрац", "coolant", "эмульси"),
        ("coolant", "coolant concentration", "refractometer", "сож", "охлаждающая жидкость"),
    ),
    (("смаз", "lubricat"), ("lubrication", "lubricant", "grease", "смазка")),
    (("тревог", "сигнализац", "alarm"), ("alarm history", "alarms", "тревоги")),
    (
        ("воздух", "ambient"),
        ("ambient temperature", "operating temperature", "температура воздуха"),
    ),
    (
        ("температур", "перегрев", "охлажд", "temperature", "overheat"),
        (
            "process temperature",
            "motor temperature",
            "spindle temperature",
            "coolant temperature",
            "coolant level",
            "warm-up",
            "перегрев",
            "температура процесса",
            "температура шпинделя",
        ),
    ),
    (
        ("оборот", "частот", "скорост", "rpm"),
        ("spindle speed", "rpm", "обороты", "частота вращения"),
    ),
    (
        ("момент", "нагрузк", "torque"),
        ("torque", "spindle load", "крутящий момент", "нагрузка шпинделя"),
    ),
    (
        ("износ", "ресурс", "наработ", "инструмент", "wear", "tool"),
        ("tool wear", "tool life", "feed time", "total time", "износ инструмента", "наработка"),
    ),
    (
        ("профилакт", "обслуживан", "preventive", "maintenance"),
        ("maintenance schedule", "coolant level", "tool life", "профилактика", "обслуживание"),
    ),
)

RISK_TERMS = {
    "failure": {
        "alarm history": 5,
        "troubleshooting": 3,
        "overheating": 4,
        "spindle load": 3,
        "motor temperature": 6,
        "coolant flow": 3,
        "tool wear": 2,
        "перегрев": 4,
        "авария": 3,
        "неисправность": 3,
        "износ": 2,
    },
    "no_failure": {
        "maintenance schedule": 5,
        "preventive maintenance": 5,
        "spindle warm-up": 9,
        "coolant concentration": 5,
        "coolant level": 4,
        "tool life": 3,
        "tool life warning": 5,
        "coolant level above": 4,
        "feed time": 2,
        "профилактика": 4,
        "обслуживание": 3,
        "наработка": 3,
        "очистка": 3,
    },
}


class ManualError(ValueError):
    pass


@dataclass(frozen=True)
class Passage:
    location: str
    text: str


@dataclass(frozen=True)
class Manual:
    filename: str
    passages: tuple[Passage, ...]

    def keyword_scores(self, question: str, prediction: str | None = None) -> dict[int, float]:
        query = question.casefold()
        terms = set(WORDS.findall(query)) - STOPWORDS
        topic_terms = {
            term
            for aliases, matches in TOPICS
            if any(alias in query for alias in aliases)
            for term in matches
        }
        focused_terms = ()
        if any(alias in query for alias in HEAD_QUERY) or (
            "головк" in query
            and any(alias in query for alias in ("вращающ", "поворотн", "углов", "фрезерн"))
        ):
            focused_terms = HEAD_TERMS
        elif any(alias in query for alias in ASSEMBLY_QUERY) and any(
            alias in query for alias in TOOLING_QUERY
        ):
            focused_terms = TOOL_ASSEMBLY_TERMS
        risk_terms = RISK_TERMS.get(prediction, {})
        texts = [passage.text.casefold() for passage in self.passages]
        matches = [terms.intersection(WORDS.findall(text)) for text in texts]
        frequency = Counter(term for found in matches for term in found)

        scores = {}
        for index, (text, found) in enumerate(zip(texts, matches, strict=True)):
            score = sum(3 / (1 + frequency[term] ** 0.5) for term in found)
            score += 2 * sum(term in text for term in topic_terms)
            score += 6 * sum(term in text for term in focused_terms)
            score += sum(weight for term, weight in risk_terms.items() if term in text)
            if score:
                score /= 1 + len(INDEX_MARKERS.findall(text))
                scores[index] = score
        return scores

    def search(self, question: str, prediction: str | None = None, *, previous_question=""):
        scores = self.keyword_scores(question, prediction)
        if not scores and previous_question:
            scores = self.keyword_scores(f"{previous_question} {question}", prediction)
        return self.sources(sorted(scores, key=scores.__getitem__, reverse=True))

    def sources(self, ranked):
        sources = []
        locations = set()
        for index in ranked:
            passage = self.passages[index]
            if passage.location in locations:
                continue
            locations.add(passage.location)
            sources.append(
                {
                    "id": len(sources) + 1,
                    "filename": self.filename,
                    "location": passage.location,
                    "text": passage.text,
                }
            )
            if len(sources) == SOURCE_LIMIT:
                break
        return sources


def pdf_blocks(data):
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise ManualError("Снимите пароль с PDF и загрузите файл повторно.")
    if len(reader.pages) > MAX_PDF_PAGES:
        raise ManualError(f"В PDF допускается до {MAX_PDF_PAGES} страниц.")
    for number, page in enumerate(reader.pages, 1):
        content = page.get_contents()
        if content is not None and len(content.get_data()) > MAX_PAGE_STREAM_BYTES:
            raise ManualError("В PDF есть слишком сложная страница. Загрузите нужные разделы.")
        yield f"стр. PDF {number}", page.extract_text() or ""


def docx_blocks(data):
    with ZipFile(BytesIO(data)) as archive:
        part = archive.getinfo("word/document.xml")
        if part.file_size > MAX_PAGE_STREAM_BYTES:
            raise ManualError("Текст DOCX слишком большой. Загрузите нужные разделы.")
        root = ElementTree.fromstring(archive.read(part), forbid_dtd=True)

    body = root.find(f"{WORD_NS}body")
    if body is None:
        raise ManualError("В DOCX не найден основной текст.")

    def paragraph_text(paragraph):
        return "".join(
            node.text or "" if node.tag == f"{WORD_NS}t" else " "
            for node in paragraph.iter()
            if node.tag in {f"{WORD_NS}t", f"{WORD_NS}tab", f"{WORD_NS}br"}
        )

    paragraphs = tables = 0
    for node in body:
        if node.tag == f"{WORD_NS}p":
            paragraphs += 1
            yield f"абзац {paragraphs}", paragraph_text(node)
        elif node.tag == f"{WORD_NS}tbl":
            tables += 1
            rows = [
                " | ".join(
                    " ".join(paragraph_text(p) for p in cell.iter(f"{WORD_NS}p"))
                    for cell in row.findall(f"{WORD_NS}tc")
                )
                for row in node.findall(f"{WORD_NS}tr")
            ]
            yield f"таблица {tables}", "\n".join(rows)


def read_manual(filename: str, data: bytes) -> Manual:
    name = PurePosixPath(filename.replace("\\", "/")).name
    suffix = PurePosixPath(name).suffix.casefold()
    if suffix not in {".pdf", ".docx"}:
        raise ManualError("Выберите файл PDF или DOCX.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ManualError("Файл превышает 24 МБ.")
    name = "".join(char for char in name if char.isprintable())[:100] or suffix

    passages = []
    total = 0
    try:
        blocks = pdf_blocks(data) if suffix == ".pdf" else docx_blocks(data)
        for location, raw in blocks:
            clean = " ".join(raw.split())
            if not clean or not any(char.isalpha() for char in clean):
                continue
            total += len(clean)
            if total > MAX_TEXT_CHARS:
                raise ManualError("Документ слишком большой. Загрузите нужные разделы.")
            start = 0
            while start < len(clean):
                end = min(start + PASSAGE_CHARS, len(clean))
                if end < len(clean):
                    boundary = clean.rfind(" ", start + PASSAGE_CHARS // 2, end)
                    if boundary != -1:
                        end = boundary
                passages.append(Passage(location, clean[start:end].strip()))
                if end == len(clean):
                    break
                overlap = clean.find(" ", end - 100, end)
                start = overlap + 1 if overlap != -1 else end
    except ManualError:
        raise
    except (
        PdfReadError,
        BadZipFile,
        DefusedXmlException,
        ParseError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OSError,
        OverflowError,
        RecursionError,
        RuntimeError,
    ) as exc:
        raise ManualError(
            "Не удалось прочитать документ. Проверьте, что файл открывается."
        ) from exc
    if not passages:
        raise ManualError(
            "В документе нет распознаваемого текста. Для скана сначала выполните OCR."
        )
    return Manual(name, tuple(passages))
