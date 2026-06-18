from __future__ import annotations

import logging
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pymupdf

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


@dataclass(frozen=True, slots=True)
class PdfPageMeta:
    page_index: int
    width: float
    height: float

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> PdfPageMeta:
        return cls(
            page_index=int(payload["page_index"]),
            width=float(payload["width"]),
            height=float(payload["height"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_index": self.page_index,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True, slots=True)
class PdfLine:
    page_index: int
    block_index: int
    line_index: int
    global_line_index: int
    bbox_2d: list[float] | None
    polygon: list[list[float]] | None
    text: str
    norm: str

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> PdfLine:
        text = str(payload.get("text") or "")
        norm = str(payload.get("norm") or normalize_geometry_match_text(text))
        bbox = payload.get("bbox_2d")
        polygon = payload.get("polygon")
        return cls(
            page_index=int(payload["page_index"]),
            block_index=int(payload["block_index"]),
            line_index=int(payload["line_index"]),
            global_line_index=int(payload["global_line_index"]),
            bbox_2d=[float(value) for value in bbox]
            if isinstance(bbox, (list, tuple))
            else None,
            polygon=[
                [float(point[0]), float(point[1])]
                for point in polygon
                if isinstance(point, (list, tuple)) and len(point) == 2
            ]
            if isinstance(polygon, (list, tuple))
            else None,
            text=text,
            norm=norm,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_index": self.page_index,
            "block_index": self.block_index,
            "line_index": self.line_index,
            "global_line_index": self.global_line_index,
            "bbox_2d": self.bbox_2d,
            "polygon": self.polygon,
            "text": self.text,
            "norm": self.norm,
        }

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]


def normalize_geometry_match_text(text: Any) -> str:
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    normalized = normalized.translate(_RENDERED_CHAR_TRANSLATIONS)
    normalized = normalized.replace("\r", "\n")
    normalized = normalized.replace("-\n", "")
    return normalize_statement_text(normalized)


def _line_bbox(line: dict[str, Any], spans: list[dict[str, Any]]) -> list[float] | None:
    bbox = line.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return [float(value) for value in bbox]

    boxes: list[tuple[float, float, float, float]] = []
    for span in spans:
        span_bbox = span.get("bbox")
        if isinstance(span_bbox, (list, tuple)) and len(span_bbox) == 4:
            boxes.append(tuple(float(value) for value in span_bbox))
    if not boxes:
        return None
    x0 = min(item[0] for item in boxes)
    y0 = min(item[1] for item in boxes)
    x1 = max(item[2] for item in boxes)
    y1 = max(item[3] for item in boxes)
    return [x0, y0, x1, y1]


def _line_polygon(line: dict[str, Any]) -> list[list[float]] | None:
    quad = line.get("quad")
    if isinstance(quad, (list, tuple)) and len(quad) == 8:
        values = [float(value) for value in quad]
        return [
            [values[0], values[1]],
            [values[2], values[3]],
            [values[4], values[5]],
            [values[6], values[7]],
        ]
    return None


def _pdf_page_line_index(
    *,
    page_index: int,
    page: Any,
    global_line_start: int,
) -> tuple[dict[str, Any], int]:
    page_rect = page.rect
    page_meta = PdfPageMeta(
        page_index=page_index,
        width=float(page_rect.width),
        height=float(page_rect.height),
    )
    lines: list[PdfLine] = []
    page_to_lines: dict[int, list[int]] = {page_index: []}
    global_line_index = global_line_start

    page_dict = page.get_text("dict", sort=True)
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
                polygon=_line_polygon(line),
                text=line_text,
                norm=normalize_geometry_match_text(line_text),
            )
            page_to_lines[page_index].append(len(lines))
            lines.append(line_record)
            global_line_index += 1

    return (
        {
            "pages": [page_meta.to_dict()],
            "lines": [line.to_dict() for line in lines],
            "page_to_lines": page_to_lines,
        },
        global_line_index,
    )


def build_pdf_page_line_index(
    *,
    page_index: int,
    page: Any,
    global_line_start: int,
) -> tuple[dict[str, Any], int]:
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


def iter_pdf_line_index_pages(source_pdf: bytes | None) -> Iterator[dict[str, Any]]:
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
        for page_index, page in enumerate(document):
            page_index_payload, global_line_index = build_pdf_page_line_index(
                page_index=page_index,
                page=page,
                global_line_start=global_line_index,
            )
            yield page_index_payload
    finally:
        document.close()


def build_pdf_line_index(source_pdf: bytes | None) -> dict[str, Any] | None:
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
        for page_index, page in enumerate(document):
            page_index_payload, _next_global_line_index = build_pdf_page_line_index(
                page_index=page_index,
                page=page,
                global_line_start=len(lines),
            )
            pages.extend(
                PdfPageMeta.from_mapping(page) for page in page_index_payload["pages"]
            )
            page_to_lines[page_index] = []
            for line in page_index_payload["lines"]:
                page_to_lines[page_index].append(len(lines))
                lines.append(PdfLine.from_mapping(line))
    finally:
        document.close()

    return {
        "pages": [page.to_dict() for page in pages],
        "lines": [line.to_dict() for line in lines],
        "page_to_lines": page_to_lines,
    }


__all__ = [
    "PdfLine",
    "PdfPageMeta",
    "build_pdf_line_index",
    "build_pdf_page_line_index",
    "iter_pdf_line_index_pages",
    "normalize_geometry_match_text",
]
