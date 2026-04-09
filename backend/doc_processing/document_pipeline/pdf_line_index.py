from __future__ import annotations

import logging
import unicodedata
from typing import Any

import pymupdf

from doc_processing.statement_verifier.normalize import normalize_statement_text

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


def build_pdf_line_index(source_pdf: bytes | None) -> dict[str, Any] | None:
    if not source_pdf:
        return None

    try:
        document = pymupdf.open(stream=source_pdf, filetype="pdf")
    except Exception:  # pragma: no cover - defensive guard around malformed PDFs
        logger.warning("Could not open source PDF for line indexing.", exc_info=True)
        return None

    pages: list[dict[str, Any]] = []
    lines: list[dict[str, Any]] = []
    page_to_lines: dict[int, list[int]] = {}

    try:
        for page_index, page in enumerate(document):
            page_rect = page.rect
            pages.append(
                {
                    "page_index": page_index,
                    "width": float(page_rect.width),
                    "height": float(page_rect.height),
                }
            )
            page_to_lines[page_index] = []

            page_dict = page.get_text("dict", sort=True)
            for block_seq, block in enumerate(page_dict.get("blocks", [])):
                if not isinstance(block, dict) or block.get("type") != 0:
                    continue

                block_number = int(block.get("number", block_seq))
                for line_seq, line in enumerate(block.get("lines", [])):
                    if not isinstance(line, dict):
                        continue

                    spans = [
                        span
                        for span in line.get("spans", [])
                        if isinstance(span, dict) and str(span.get("text") or "").strip()
                    ]
                    if not spans:
                        continue

                    line_text = "".join(str(span.get("text") or "") for span in spans).strip()
                    if not line_text:
                        continue

                    bbox = _line_bbox(line, spans)
                    global_line_index = len(lines)
                    line_record = {
                        "page_index": page_index,
                        "block_index": block_number,
                        "line_index": int(line.get("number", line_seq)),
                        "global_line_index": global_line_index,
                        "bbox_2d": bbox,
                        "polygon": _line_polygon(line),
                        "text": line_text,
                        "norm": normalize_geometry_match_text(line_text),
                    }
                    lines.append(line_record)
                    page_to_lines[page_index].append(global_line_index)
    finally:
        document.close()

    return {
        "pages": pages,
        "lines": lines,
        "page_to_lines": page_to_lines,
    }


__all__ = ["build_pdf_line_index", "normalize_geometry_match_text"]
