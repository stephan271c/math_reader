from __future__ import annotations

import logging
import unicodedata
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, NotRequired, TypedDict, cast

import pymupdf

from doc_processing.layout.geometry_types import PdfRect
from doc_processing.latex_utils.statements.normalization import normalize_statement_text

logger = logging.getLogger(__name__)

_RENDERED_CHAR_TRANSLATIONS = str.maketrans(
    {
        "\u00a0": " ",
        "\u00ad": "",
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00d7": " x ",
        "\u00f7": " / ",
        "\u2264": " le ",
        "\u2265": " ge ",
        "\u2260": " ne ",
        "\u221e": " infty ",
        "\u2211": " sum ",
        "\u220f": " prod ",
        "\u222b": " int ",
        "\u221a": " sqrt ",
        "\u2248": " approx ",
        "\u221d": " prop ",
        "\u2192": " to ",
        "\u2190": " from ",
        "\u2194": " iff ",
        "\u21d2": " implies ",
        "\u21d4": " iff ",
        "\u2208": " in ",
        "\u2209": " notin ",
        "\u2282": " subset ",
        "\u2286": " subseteq ",
        "\u2283": " supset ",
        "\u2287": " supseteq ",
        "\u2229": " cap ",
        "\u222a": " cup ",
        "\u2200": " forall ",
        "\u2203": " exists ",
        "\u2205": " emptyset ",
        "\u03b1": " alpha ",
        "\u03b2": " beta ",
        "\u03b3": " gamma ",
        "\u03b4": " delta ",
        "\u03b5": " epsilon ",
        "\u03b6": " zeta ",
        "\u03b7": " eta ",
        "\u03b8": " theta ",
        "\u03b9": " iota ",
        "\u03ba": " kappa ",
        "\u03bb": " lambda ",
        "\u03bc": " mu ",
        "\u03bd": " nu ",
        "\u03be": " xi ",
        "\u03bf": " omicron ",
        "\u03c0": " pi ",
        "\u03c1": " rho ",
        "\u03c3": " sigma ",
        "\u03c4": " tau ",
        "\u03c5": " upsilon ",
        "\u03c6": " phi ",
        "\u03c7": " chi ",
        "\u03c8": " psi ",
        "\u03c9": " omega ",
        "\u0393": " gamma ",
        "\u0394": " delta ",
        "\u0398": " theta ",
        "\u039b": " lambda ",
        "\u039e": " xi ",
        "\u03a0": " pi ",
        "\u03a3": " sigma ",
        "\u03a6": " phi ",
        "\u03a8": " psi ",
        "\u03a9": " omega ",
    }
)


class PdfLineIndexBuildError(ValueError):
    """Source PDF bytes could not produce a required PDF line index."""


def _strict_int(value: Any, *, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer.")
    return value


def _page_to_lines_page_index(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("page_to_lines page index must be an integer.")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        if value.startswith("-"):
            digits = value[1:]
        else:
            digits = value
        if digits and digits.isdecimal():
            return int(value)
    raise ValueError("page_to_lines page index must be an integer.")


@dataclass(frozen=True, slots=True)
class PdfPageMeta:
    page_index: int
    width: float
    height: float

    def __post_init__(self) -> None:
        _strict_int(self.page_index, field_name="page_index")
        if (
            not isinstance(self.width, (int, float))
            or isinstance(self.width, bool)
            or not isinstance(self.height, (int, float))
            or isinstance(self.height, bool)
        ):
            raise ValueError("PDF line index page metadata is malformed.")
        object.__setattr__(self, "width", float(self.width))
        object.__setattr__(self, "height", float(self.height))

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> PdfPageMeta:
        return cls(
            page_index=payload["page_index"],
            width=payload["width"],
            height=payload["height"],
        )

    def to_dict(self) -> PdfPageMetaPayload:
        payload: PdfPageMetaPayload = {
            "page_index": self.page_index,
            "width": self.width,
            "height": self.height,
        }
        return payload


class PdfPageMetaPayload(TypedDict):
    page_index: int
    width: float
    height: float


class PdfLinePayload(TypedDict):
    page_index: int
    block_index: int
    line_index: int
    global_line_index: int
    bbox_2d: list[float]
    text: str
    norm: NotRequired[str]


class PdfLineIndexPayload(TypedDict):
    pages: list[PdfPageMetaPayload]
    lines: list[PdfLinePayload]
    page_to_lines: dict[int, list[int]]


PdfTextPageDict = Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class PdfLine:
    page_index: int
    block_index: int
    line_index: int
    global_line_index: int
    bbox_2d: PdfRect
    text: str
    norm: str

    def __post_init__(self) -> None:
        _strict_int(self.page_index, field_name="page_index")
        _strict_int(self.block_index, field_name="block_index")
        _strict_int(self.line_index, field_name="line_index")
        _strict_int(self.global_line_index, field_name="global_line_index")
        if not isinstance(self.bbox_2d, PdfRect):
            raise ValueError("PDF line bbox_2d must be a PdfRect.")
        if not isinstance(self.text, str):
            raise ValueError("PDF line text must be a string.")
        if not isinstance(self.norm, str):
            raise ValueError("PDF line norm must be a string.")

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> PdfLine:
        text = payload["text"]
        if not isinstance(text, str):
            raise ValueError("PDF line text must be a string.")
        if "norm" in payload:
            norm = payload["norm"]
            if not isinstance(norm, str):
                raise ValueError("PDF line norm must be a string.")
        else:
            norm = normalize_geometry_match_text(text)
        return cls(
            page_index=_strict_int(payload["page_index"], field_name="page_index"),
            block_index=_strict_int(payload["block_index"], field_name="block_index"),
            line_index=_strict_int(payload["line_index"], field_name="line_index"),
            global_line_index=_strict_int(
                payload["global_line_index"], field_name="global_line_index"
            ),
            bbox_2d=PdfRect.from_bbox(payload["bbox_2d"]),
            text=text,
            norm=norm,
        )

    def to_payload(self) -> PdfLinePayload:
        return {
            "page_index": self.page_index,
            "block_index": self.block_index,
            "line_index": self.line_index,
            "global_line_index": self.global_line_index,
            "bbox_2d": self.bbox_2d.to_list(),
            "text": self.text,
            "norm": self.norm,
        }


def _expected_page_to_lines(
    *,
    pages: list[PdfPageMeta],
    lines: list[PdfLine],
) -> dict[int, list[int]]:
    expected_page_to_lines: dict[int, list[int]] = {
        page.page_index: [] for page in pages
    }
    for line_index, line in enumerate(lines):
        if line.page_index not in expected_page_to_lines:
            raise ValueError("PDF line index line references an unknown page.")
        expected_page_to_lines[line.page_index].append(line_index)
    return expected_page_to_lines


def _validate_pdf_line_index_parts(
    *,
    pages: list[PdfPageMeta],
    lines: list[PdfLine],
    page_to_lines: dict[int, list[int]],
) -> None:
    if (
        not isinstance(pages, list)
        or not isinstance(lines, list)
        or not isinstance(page_to_lines, dict)
    ):
        raise ValueError("PDF line index payload is malformed.")

    for page in pages:
        if not isinstance(page, PdfPageMeta):
            raise ValueError("PDF line index pages must be PdfPageMeta values.")
    for line in lines:
        if not isinstance(line, PdfLine):
            raise ValueError("PDF line index lines must be PdfLine values.")

    page_indices = [page.page_index for page in pages]
    if len(set(page_indices)) != len(page_indices):
        raise ValueError("PDF line index contains duplicate pages.")
    page_index_set = set(page_indices)

    global_line_indices = [line.global_line_index for line in lines]
    if len(set(global_line_indices)) != len(global_line_indices):
        raise ValueError("PDF line index contains duplicate global_line_index values.")

    expected_page_to_lines = _expected_page_to_lines(pages=pages, lines=lines)
    actual_page_to_lines: dict[int, list[int]] = {}
    for raw_page_index, raw_line_indices in page_to_lines.items():
        page_index = _strict_int(
            raw_page_index,
            field_name="page_to_lines page index",
        )
        if page_index not in page_index_set:
            raise ValueError("PDF line index page_to_lines references an unknown page.")
        if not isinstance(raw_line_indices, list):
            raise ValueError("PDF line index page_to_lines entries must be lists.")
        line_indices: list[int] = []
        for raw_line_index in raw_line_indices:
            line_index = _strict_int(
                raw_line_index,
                field_name="page_to_lines line index",
            )
            if line_index < 0 or line_index >= len(lines):
                raise ValueError(
                    "PDF line index page_to_lines references an unknown line."
                )
            if lines[line_index].page_index != page_index:
                raise ValueError(
                    "PDF line index page_to_lines references a line from another page."
                )
            line_indices.append(line_index)
        actual_page_to_lines[page_index] = line_indices

    if set(actual_page_to_lines) != set(page_indices):
        raise ValueError("PDF line index page_to_lines must match pages.")
    if actual_page_to_lines != expected_page_to_lines:
        raise ValueError("PDF line index page_to_lines must match lines.")


@dataclass(frozen=True, slots=True)
class PdfLineIndex:
    pages: list[PdfPageMeta]
    lines: list[PdfLine]
    page_to_lines: dict[int, list[int]]

    def __post_init__(self) -> None:
        _validate_pdf_line_index_parts(
            pages=self.pages,
            lines=self.lines,
            page_to_lines=self.page_to_lines,
        )

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> PdfLineIndex:
        pages_payload = payload["pages"]
        lines_payload = payload["lines"]
        page_to_lines_payload = payload["page_to_lines"]
        if (
            not isinstance(pages_payload, list)
            or not isinstance(lines_payload, list)
            or not isinstance(page_to_lines_payload, dict)
        ):
            raise ValueError("PDF line index payload is malformed.")

        pages: list[PdfPageMeta] = []
        for page in pages_payload:
            if not isinstance(page, dict):
                raise ValueError("PDF line index page metadata must be mappings.")
            pages.append(PdfPageMeta.from_mapping(page))

        lines: list[PdfLine] = []
        for line in lines_payload:
            if not isinstance(line, dict):
                raise ValueError("PDF line index lines must be mappings.")
            lines.append(PdfLine.from_mapping(line))

        page_to_lines: dict[int, list[int]] = {}
        for raw_page_index, raw_line_indices in page_to_lines_payload.items():
            if not isinstance(raw_line_indices, list):
                raise ValueError("PDF line index page_to_lines entries must be lists.")
            page_index = _page_to_lines_page_index(raw_page_index)
            if page_index in page_to_lines:
                raise ValueError(
                    "PDF line index page_to_lines contains duplicate page mappings."
                )
            line_indices: list[int] = []
            for raw_line_index in raw_line_indices:
                line_index = _strict_int(
                    raw_line_index,
                    field_name="page_to_lines line index",
                )
                line_indices.append(line_index)
            page_to_lines[page_index] = line_indices

        return cls(
            pages=pages,
            lines=lines,
            page_to_lines=page_to_lines,
        )

    def to_payload(self) -> PdfLineIndexPayload:
        payload: PdfLineIndexPayload = {
            "pages": [page.to_dict() for page in self.pages],
            "lines": [line.to_payload() for line in self.lines],
            "page_to_lines": {
                page_index: list(line_indices)
                for page_index, line_indices in self.page_to_lines.items()
            },
        }
        return payload


def normalize_geometry_match_text(text: Any) -> str:
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    normalized = normalized.translate(_RENDERED_CHAR_TRANSLATIONS)
    normalized = normalized.replace("\r", "\n")
    normalized = normalized.replace("-\n", "")
    return normalize_statement_text(normalized)


def _line_bbox(line: dict[str, Any], spans: list[dict[str, Any]]) -> PdfRect:
    bbox = line.get("bbox")
    try:
        return PdfRect.from_bbox(bbox, field_name="line.bbox")
    except ValueError:
        pass

    boxes: list[PdfRect] = []
    for span in spans:
        span_bbox = span.get("bbox")
        try:
            boxes.append(PdfRect.from_bbox(span_bbox, field_name="span.bbox"))
        except ValueError:
            continue
    if not boxes:
        raise ValueError("PDF text line is missing required bbox geometry.")
    x0 = min(item.x0 for item in boxes)
    y0 = min(item.y0 for item in boxes)
    x1 = max(item.x1 for item in boxes)
    y1 = max(item.y1 for item in boxes)
    return PdfRect(x0, y0, x1, y1)


def _pdf_text_page_line_index(
    *,
    page_index: int,
    page_width: float,
    page_height: float,
    page_dict: PdfTextPageDict,
    global_line_start: int,
) -> tuple[PdfLineIndex, int]:
    page_meta = PdfPageMeta(
        page_index=page_index,
        width=page_width,
        height=page_height,
    )
    lines: list[PdfLine] = []
    page_to_lines: dict[int, list[int]] = {page_index: []}
    global_line_index = global_line_start

    for block_seq, block in enumerate(page_dict.get("blocks", [])):
        if not isinstance(block, dict) or block.get("type") != 0:
            continue

        block_number = int(block.get("number", block_seq))
        for line_seq, line in enumerate(block.get("lines", [])):
            if not isinstance(line, dict):
                continue

            raw_spans = [
                span for span in line.get("spans", []) if isinstance(span, dict)
            ]
            spans = [span for span in raw_spans if str(span.get("text") or "").strip()]
            if not spans:
                continue

            line_text = "".join(str(span.get("text") or "") for span in raw_spans)
            line_text = line_text.strip()
            if not line_text:
                continue

            bbox = _line_bbox(line, spans)
            line_record = PdfLine(
                page_index=page_index,
                block_index=block_number,
                line_index=int(line.get("number", line_seq)),
                global_line_index=global_line_index,
                bbox_2d=bbox,
                text=line_text,
                norm=normalize_geometry_match_text(line_text),
            )
            page_to_lines[page_index].append(len(lines))
            lines.append(line_record)
            global_line_index += 1

    return PdfLineIndex(
        pages=[page_meta],
        lines=lines,
        page_to_lines=page_to_lines,
    ), global_line_index


def _pdf_page_line_index(
    *,
    page_index: int,
    page: pymupdf.Page,
    global_line_start: int,
) -> tuple[PdfLineIndex, int]:
    page_rect = page.rect
    return _pdf_text_page_line_index(
        page_index=page_index,
        page_width=float(page_rect.width),
        page_height=float(page_rect.height),
        page_dict=cast(PdfTextPageDict, page.get_text("dict", sort=True)),
        global_line_start=global_line_start,
    )


def build_pdf_page_line_index(
    *,
    page_index: int,
    page: pymupdf.Page,
    global_line_start: int,
) -> tuple[PdfLineIndex, int]:
    """Build a page-local line index for an already-open PyMuPDF page.

    The caller owns opening, closing, and validating the containing PDF
    document. ``global_line_start`` is used as the first stable global line id,
    and the returned integer is the next global line id after this page. The
    payload contains exactly one page metadata entry plus this page's extracted
    line records.
    """
    return _pdf_page_line_index(
        page_index=page_index,
        page=page,
        global_line_start=global_line_start,
    )


def iter_pdf_document_pages(
    document: pymupdf.Document,
) -> Iterator[tuple[int, pymupdf.Page]]:
    for page_index in range(len(document)):
        yield page_index, document[page_index]


def iter_pdf_line_index_pages(source_pdf: bytes | None) -> Iterator[PdfLineIndex]:
    """Yield page-local line indexes while preserving global line ids."""
    if not source_pdf:
        return

    try:
        document = pymupdf.open(stream=source_pdf, filetype="pdf")
    except Exception:  # pragma: no cover - defensive guard around malformed PDFs
        logger.warning("Could not open source PDF for line indexing.", exc_info=True)
        return

    global_line_index = 0
    try:
        for page_index, page in iter_pdf_document_pages(document):
            page_index_payload, global_line_index = build_pdf_page_line_index(
                page_index=page_index,
                page=page,
                global_line_start=global_line_index,
            )
            yield page_index_payload
    finally:
        document.close()


def build_pdf_line_index(source_pdf: bytes | None) -> PdfLineIndex | None:
    if not source_pdf:
        return None

    try:
        document = pymupdf.open(stream=source_pdf, filetype="pdf")
    except Exception:  # pragma: no cover - defensive guard around malformed PDFs
        logger.warning("Could not open source PDF for line indexing.", exc_info=True)
        return None

    pages: list[PdfPageMeta] = []
    lines: list[PdfLine] = []
    page_to_lines: dict[int, list[int]] = {}

    try:
        for page_index, page in iter_pdf_document_pages(document):
            page_index_payload, _next_global_line_index = build_pdf_page_line_index(
                page_index=page_index,
                page=page,
                global_line_start=len(lines),
            )
            pages.extend(page_index_payload.pages)
            page_to_lines[page_index] = []
            for line in page_index_payload.lines:
                page_to_lines[page_index].append(len(lines))
                lines.append(line)
    finally:
        document.close()

    return PdfLineIndex(
        pages=pages,
        lines=lines,
        page_to_lines=page_to_lines,
    )


def build_required_pdf_line_index(source_pdf: bytes) -> PdfLineIndex:
    if not isinstance(source_pdf, bytes):
        raise PdfLineIndexBuildError("source_pdf must contain source PDF bytes.")
    if not source_pdf:
        raise PdfLineIndexBuildError("source_pdf must contain source PDF bytes.")

    pdf_line_index = build_pdf_line_index(source_pdf)
    if pdf_line_index is None:
        raise PdfLineIndexBuildError(
            "source_pdf could not be opened as a PDF for layout indexing."
        )
    return pdf_line_index


__all__ = [
    "PdfLine",
    "PdfLineIndex",
    "PdfLineIndexPayload",
    "PdfLinePayload",
    "PdfLineIndexBuildError",
    "PdfPageMeta",
    "PdfPageMetaPayload",
    "build_pdf_line_index",
    "build_pdf_page_line_index",
    "build_required_pdf_line_index",
    "iter_pdf_document_pages",
    "iter_pdf_line_index_pages",
    "normalize_geometry_match_text",
]
