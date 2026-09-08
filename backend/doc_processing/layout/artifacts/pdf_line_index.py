"""Build and validate zero-based PDF page/line geometry used by layout matching."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, NotRequired, TypedDict, cast

import pymupdf
from pymupdf.mupdf import FzErrorBase

from ..geometry_types import PdfRect
from doc_processing.latex_utils.syntax.text import (
    SEMANTIC_LATEX_COMMAND_TOKEN_MAP,
    normalize_latex_text,
)
from doc_processing.latex_utils.syntax.rendered import (
    RENDERED_CHARACTER_TRANSLATION,
)

PDF_LINE_INDEX_VERSION = 1


class PdfLineIndexBuildError(ValueError):
    """Source PDF bytes could not produce a required PDF line index."""


_PYMUPDF_CONTENT_FAILURES = (
    pymupdf.FileDataError,
    FzErrorBase,
)


def _strict_int(value: Any, *, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer.")
    return value


def _decoded_int(value: Any, *, field_name: str) -> int:
    """Convert one untrusted PyMuPDF numeric field at its decode boundary."""

    try:
        return int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PdfLineIndexBuildError(
            f"Decoded PDF {field_name} is not an integer."
        ) from exc


def _decoded_float(value: Any, *, field_name: str) -> float:
    """Convert one untrusted PyMuPDF geometry field at its decode boundary."""

    try:
        return float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PdfLineIndexBuildError(
            f"Decoded PDF {field_name} is not numeric."
        ) from exc


def _decoded_list(payload: dict[str, Any], field_name: str) -> list[Any]:
    """Read one list-valued field from PyMuPDF's decoded text dictionary."""

    value = payload.get(field_name, [])
    if not isinstance(value, list):
        raise PdfLineIndexBuildError(f"Decoded PDF {field_name} must be a list.")
    return value


def _decoded_text(value: Any, *, field_name: str) -> str:
    """Convert one untrusted PyMuPDF text field without widening later catches."""

    try:
        return str(value or "")
    except (TypeError, ValueError, OverflowError) as exc:
        raise PdfLineIndexBuildError(f"Decoded PDF {field_name} is not text.") from exc


@dataclass(frozen=True, slots=True)
class PdfPageMeta:
    """PDF page dimensions keyed by the zero-based PyMuPDF page index."""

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


@dataclass(frozen=True, slots=True)
class PdfLine:
    """One rendered PDF text line in finite PDF page coordinates."""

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
) -> dict[int, list[int]]:
    if not isinstance(pages, list) or not isinstance(lines, list):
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

    global_line_indices = [line.global_line_index for line in lines]
    if len(set(global_line_indices)) != len(global_line_indices):
        raise ValueError("PDF line index contains duplicate global_line_index values.")

    return _expected_page_to_lines(pages=pages, lines=lines)


@dataclass(frozen=True, slots=True)
class PdfLineIndex:
    """Validated full-document line index grouped by zero-based page index."""

    pages: list[PdfPageMeta]
    lines: list[PdfLine]
    page_to_lines: dict[int, list[int]] = field(init=False)
    _page_by_index: dict[int, PdfPageMeta] = field(init=False, repr=False)
    lines_by_global_index: Mapping[int, PdfLine] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        page_to_lines = _validate_pdf_line_index_parts(
            pages=self.pages,
            lines=self.lines,
        )
        object.__setattr__(self, "page_to_lines", page_to_lines)
        object.__setattr__(
            self,
            "lines_by_global_index",
            MappingProxyType({line.global_line_index: line for line in self.lines}),
        )
        object.__setattr__(
            self,
            "_page_by_index",
            {page.page_index: page for page in self.pages},
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> PdfLineIndex:
        pages_payload = payload["pages"]
        lines_payload = payload["lines"]
        if not isinstance(pages_payload, list) or not isinstance(lines_payload, list):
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

        return cls(pages=pages, lines=lines)

    def to_payload(self) -> PdfLineIndexPayload:
        payload: PdfLineIndexPayload = {
            "pages": [page.to_dict() for page in self.pages],
            "lines": [line.to_payload() for line in self.lines],
        }
        return payload

    def lines_for_page(self, page_index: int) -> tuple[PdfLine, ...]:
        """Read canonical page membership by position, preserving sparse IDs."""

        return tuple(
            self.lines[position] for position in self.page_to_lines.get(page_index, ())
        )

    def page_view(self, page_index: int) -> PdfLineIndex:
        """Return a page-local immutable-record view without rebuilding geometry."""

        positions = self.page_to_lines.get(page_index)
        if positions is None:
            raise KeyError(page_index)
        page_meta = self._page_by_index[page_index]
        return PdfLineIndex(
            pages=[page_meta],
            lines=[self.lines[position] for position in positions],
        )


def normalize_geometry_match_text(text: Any) -> str:
    """Normalize OCR markup and rendered PDF text for geometric alignment."""
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    normalized = normalized.translate(RENDERED_CHARACTER_TRANSLATION)
    normalized = normalized.replace("\r", "\n")
    normalized = normalized.replace("-\n", "")
    return normalize_latex_text(
        normalized,
        command_token_map=SEMANTIC_LATEX_COMMAND_TOKEN_MAP,
    )


def _line_bbox(line: dict[str, Any], spans: list[dict[str, Any]]) -> PdfRect:
    bbox = line.get("bbox")
    geometry_failure: Exception | None = None
    try:
        return PdfRect.from_bbox(bbox, field_name="line.bbox")
    except ValueError as exc:
        geometry_failure = exc

    # PyMuPDF can omit or mangle a line bbox even when span boxes are usable;
    # the union preserves the same PDF page coordinate space.
    boxes: list[PdfRect] = []
    for span in spans:
        span_bbox = span.get("bbox")
        try:
            boxes.append(PdfRect.from_bbox(span_bbox, field_name="span.bbox"))
        except ValueError as exc:
            geometry_failure = exc
            continue
    if not boxes:
        raise PdfLineIndexBuildError(
            "Decoded PDF text line has malformed geometry."
        ) from geometry_failure
    x0 = min(item.x0 for item in boxes)
    y0 = min(item.y0 for item in boxes)
    x1 = max(item.x1 for item in boxes)
    y1 = max(item.y1 for item in boxes)
    return PdfRect(x0, y0, x1, y1)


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
    page_rect = page.rect
    page_meta = PdfPageMeta(
        page_index=page_index,
        width=_decoded_float(page_rect.width, field_name="page width"),
        height=_decoded_float(page_rect.height, field_name="page height"),
    )
    decoded_page = page.get_text("dict", sort=True)
    if not isinstance(decoded_page, dict):
        raise PdfLineIndexBuildError("Decoded PDF page must be a mapping.")
    page_dict = cast(dict[str, Any], decoded_page)
    lines: list[PdfLine] = []
    global_line_index = global_line_start

    for block_seq, block in enumerate(_decoded_list(page_dict, "blocks")):
        if not isinstance(block, dict) or block.get("type") != 0:
            continue

        block_number = _decoded_int(
            block.get("number", block_seq), field_name="block number"
        )
        for line_seq, line in enumerate(_decoded_list(block, "lines")):
            if not isinstance(line, dict):
                continue

            decoded_spans = _decoded_list(line, "spans")
            raw_spans = [span for span in decoded_spans if isinstance(span, dict)]
            spans = [
                span
                for span in raw_spans
                if _decoded_text(span.get("text"), field_name="span text")
                .replace("\x00", "")
                .strip()
            ]
            if not spans:
                continue

            line_text = "".join(
                _decoded_text(span.get("text"), field_name="span text")
                for span in raw_spans
            ).replace("\x00", "")
            line_text = line_text.strip()
            if not line_text:
                continue

            bbox = _line_bbox(line, spans)
            line_record = PdfLine(
                page_index=page_meta.page_index,
                block_index=block_number,
                line_index=_decoded_int(
                    line.get("number", line_seq), field_name="line number"
                ),
                global_line_index=global_line_index,
                bbox_2d=bbox,
                text=line_text,
                norm=normalize_geometry_match_text(line_text),
            )
            lines.append(line_record)
            global_line_index += 1

    return PdfLineIndex(pages=[page_meta], lines=lines), global_line_index


def iter_pdf_document_pages(
    document: pymupdf.Document,
) -> Iterator[tuple[int, pymupdf.Page]]:
    for page_index in range(len(document)):
        yield page_index, document[page_index]


def build_pdf_line_index(source_pdf: bytes) -> PdfLineIndex:
    """Build a full-document PDF line index or raise a contract error.

    Malformed or unsupported PDF content may fail after the document has opened,
    while its page tree is traversed or text geometry is decoded.  Those ordinary
    failures are part of this builder's input boundary and are normalized here so
    callers do not need to know which PyMuPDF operation discovered the damage.
    Process-control exceptions remain process control, and the opened document is
    closed exactly once on every path.
    """
    if not isinstance(source_pdf, bytes):
        raise PdfLineIndexBuildError("source_pdf must contain source PDF bytes.")
    if not source_pdf:
        raise PdfLineIndexBuildError("source_pdf must contain source PDF bytes.")

    try:
        document = pymupdf.open(stream=source_pdf, filetype="pdf")
    except _PYMUPDF_CONTENT_FAILURES as exc:
        raise PdfLineIndexBuildError(
            "source_pdf could not be opened as a PDF for layout indexing."
        ) from exc

    build_completed = False
    try:
        pages: list[PdfPageMeta] = []
        lines: list[PdfLine] = []
        try:
            for page_index, page in iter_pdf_document_pages(document):
                page_index_payload, _next_global_line_index = build_pdf_page_line_index(
                    page_index=page_index,
                    page=page,
                    global_line_start=len(lines),
                )
                pages.extend(page_index_payload.pages)
                lines.extend(page_index_payload.lines)
        except _PYMUPDF_CONTENT_FAILURES as exc:
            raise PdfLineIndexBuildError(
                "source_pdf could not produce a PDF line index."
            ) from exc

        # This aggregate is assembled exclusively from validated page indexes.
        # Its validation failures are internal invariant failures, not malformed
        # source-content failures, and must remain visible to callers.
        line_index = PdfLineIndex(pages=pages, lines=lines)
        build_completed = True
    finally:
        if build_completed:
            document.close()
        else:
            try:
                document.close()
            except Exception:
                # Cleanup failure must not erase a pending parser, programming,
                # invariant, or process-control exception.
                pass
    return line_index


__all__ = [
    "PDF_LINE_INDEX_VERSION",
    "PdfLine",
    "PdfLineIndex",
    "PdfLineIndexPayload",
    "PdfLinePayload",
    "PdfLineIndexBuildError",
    "PdfPageMeta",
    "PdfPageMetaPayload",
    "build_pdf_line_index",
    "build_pdf_page_line_index",
    "iter_pdf_document_pages",
    "normalize_geometry_match_text",
]
