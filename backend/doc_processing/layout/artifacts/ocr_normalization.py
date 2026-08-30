"""Conservative provider-neutral normalization for admitted OCR Markdown."""

from __future__ import annotations

import re
from collections.abc import Iterable

from doc_processing.layout.artifacts.ocr_blocks import (
    is_textual_ocr_block,
    iter_ocr_page_blocks,
)
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent


# Bump this when the authoritative OCR Markdown character sequence policy changes.
# Persisting new OCR already increments the document's ``ocr_revision``; every
# alignment, statement, and RAG artifact is fenced by that document revision.
OCR_NORMALIZATION_REVISION = 1

_COMMAND_ARGUMENT_SPACE_RE = re.compile(r"(\\[A-Za-z]+\*?)[ \t]+(?=\{)")
_SCRIPT_SPACE_RE = re.compile(r"[ \t]*([_^])[ \t]*")
_OPEN_BRACE_SPACE_RE = re.compile(r"(?<!\\)\{[ \t]+")
_CLOSE_BRACE_SPACE_RE = re.compile(r"[ \t]+(?<!\\)\}")
# These arguments are parsed in text mode, where source whitespace has visible
# meaning. Only the horizontal gap between the command and its brace is syntax.
_TEXT_MODE_COMMANDS = frozenset(
    {
        r"\emph",
        r"\hbox",
        r"\mbox",
        r"\text",
        r"\textbf",
        r"\textit",
        r"\textmd",
        r"\textnormal",
        r"\textrm",
        r"\textsf",
        r"\texttt",
        r"\textup",
    }
)


def normalize_ocr_math_whitespace(text: str, *, assume_math: bool = False) -> str:
    """Remove only insignificant horizontal TeX whitespace in recognized math.

    Markdown code spans are opaque. Ordinary prose, whitespace between symbols,
    explicit TeX spacing commands, and all line boundaries are preserved.
    """

    if assume_math:
        return _normalize_math_body(text)

    normalized: list[str] = []
    cursor = 0
    while cursor < len(text):
        if text[cursor] == "`":
            run_end = cursor + 1
            while run_end < len(text) and text[run_end] == "`":
                run_end += 1
            marker = text[cursor:run_end]
            close = text.find(marker, run_end)
            if close < 0:
                normalized.append(text[cursor:])
                break
            close += len(marker)
            normalized.append(text[cursor:close])
            cursor = close
            continue

        slash_delimiter = _slash_math_delimiter_at(text, cursor)
        if slash_delimiter is not None:
            opening, closing = slash_delimiter
            close = text.find(closing, cursor + len(opening))
            if close >= 0:
                normalized.append(opening)
                normalized.append(
                    _normalize_math_body(text[cursor + len(opening) : close])
                )
                normalized.append(closing)
                cursor = close + len(closing)
                continue

        if text[cursor] == "$" and not _is_escaped(text, cursor):
            marker = "$$" if text.startswith("$$", cursor) else "$"
            close = _find_dollar_close(text, cursor + len(marker), marker)
            if close >= 0:
                normalized.append(marker)
                normalized.append(
                    _normalize_math_body(text[cursor + len(marker) : close])
                )
                normalized.append(marker)
                cursor = close + len(marker)
                continue

        normalized.append(text[cursor])
        cursor += 1

    return "".join(normalized)


def normalize_canonical_ocr_content(
    content: CanonicalOcrContent,
) -> CanonicalOcrContent:
    """Normalize the authoritative Markdown and project its block boundaries."""

    blocks = content.copy_blocks()
    block_spans = _locate_textual_blocks(content)
    formula_spans = _merge_touching_spans(
        (start, end)
        for _page_index, _block_index, start, end, label in block_spans
        if label == "formula"
    )
    markdown_parts: list[str] = []
    cursor = 0
    for start, end in formula_spans:
        markdown_parts.append(
            normalize_ocr_math_whitespace(content.markdown[cursor:start])
        )
        markdown_parts.append(
            normalize_ocr_math_whitespace(
                content.markdown[start:end],
                assume_math=True,
            )
        )
        cursor = end
    markdown_parts.append(normalize_ocr_math_whitespace(content.markdown[cursor:]))

    normalized_markdown = "".join(markdown_parts)
    boundary_projection = _deletion_boundary_projection(
        content.markdown,
        normalized_markdown,
    )
    located_blocks = {
        (page_index, block_index): (start, end)
        for page_index, block_index, start, end, _label in block_spans
    }
    for page_index, page in enumerate(blocks):
        for block_index, block in enumerate(page):
            if not is_textual_ocr_block(block):
                continue
            raw_span = located_blocks.get((page_index, block_index))
            if raw_span is None:
                # Some providers include decorative block text that is not present
                # verbatim in Markdown. Keep the historical best-effort behavior for
                # those blocks; exact alignment already ignores them.
                block["content"] = normalize_ocr_math_whitespace(
                    block["content"],
                    assume_math=block["label"] == "formula",
                )
                continue
            start, end = raw_span
            block["content"] = normalized_markdown[
                boundary_projection[start] : boundary_projection[end]
            ]

    return CanonicalOcrContent.from_owned(
        markdown=normalized_markdown,
        blocks=blocks,
    )


def _normalize_math_body(text: str) -> str:
    normalized: list[str] = []
    segment_start = 0
    cursor = 0
    while cursor < len(text):
        text_argument = _text_mode_argument_at(text, cursor)
        if text_argument is None:
            cursor += 1
            continue

        command_end, brace_start, brace_end = text_argument
        normalized.append(_normalize_math_syntax(text[segment_start:cursor]))
        normalized.append(text[cursor:command_end])
        normalized.append("{")
        normalized.append(_normalize_text_payload(text[brace_start + 1 : brace_end]))
        normalized.append("}")
        cursor = brace_end + 1
        segment_start = cursor

    normalized.append(_normalize_math_syntax(text[segment_start:]))
    return "".join(normalized)


def _normalize_text_payload(text: str) -> str:
    """Normalize recognized nested TeX structure without rewriting prose."""

    normalized: list[str] = []
    cursor = 0
    while cursor < len(text):
        if text[cursor] == "`":
            run_end = cursor + 1
            while run_end < len(text) and text[run_end] == "`":
                run_end += 1
            marker = text[cursor:run_end]
            close = text.find(marker, run_end)
            if close < 0:
                normalized.append(text[cursor:])
                break
            close += len(marker)
            normalized.append(text[cursor:close])
            cursor = close
            continue

        text_argument = _text_mode_argument_at(text, cursor)
        if text_argument is not None:
            command_end, brace_start, brace_end = text_argument
            normalized.append(text[cursor:command_end])
            normalized.append("{")
            normalized.append(
                _normalize_text_payload(text[brace_start + 1 : brace_end])
            )
            normalized.append("}")
            cursor = brace_end + 1
            continue

        slash_delimiter = _slash_math_delimiter_at(text, cursor)
        if slash_delimiter is not None:
            opening, closing = slash_delimiter
            close = text.find(closing, cursor + len(opening))
            if close >= 0:
                normalized.append(opening)
                normalized.append(
                    _normalize_math_body(text[cursor + len(opening) : close])
                )
                normalized.append(closing)
                cursor = close + len(closing)
                continue

        if text[cursor] == "$" and not _is_escaped(text, cursor):
            marker = "$$" if text.startswith("$$", cursor) else "$"
            close = _find_dollar_close(text, cursor + len(marker), marker)
            if close >= 0:
                normalized.append(marker)
                normalized.append(
                    _normalize_math_body(text[cursor + len(marker) : close])
                )
                normalized.append(marker)
                cursor = close + len(marker)
                continue

        command_end = _command_before_braced_argument(text, cursor)
        if command_end is not None:
            normalized.append(text[cursor:command_end])
            normalized.append("{")
            cursor = command_end
            while cursor < len(text) and text[cursor] in " \t":
                cursor += 1
            cursor += 1
            continue

        normalized.append(text[cursor])
        cursor += 1

    return "".join(normalized)


def _command_before_braced_argument(text: str, index: int) -> int | None:
    if text[index] != "\\" or _is_escaped(text, index):
        return None
    command_end = index + 1
    while command_end < len(text) and text[command_end].isalpha():
        command_end += 1
    if command_end == index + 1:
        return None
    if command_end < len(text) and text[command_end] == "*":
        command_end += 1
    brace_start = command_end
    while brace_start < len(text) and text[brace_start] in " \t":
        brace_start += 1
    if brace_start >= len(text) or text[brace_start] != "{":
        return None
    return command_end


def _normalize_math_syntax(text: str) -> str:
    text = _COMMAND_ARGUMENT_SPACE_RE.sub(r"\1", text)
    text = _SCRIPT_SPACE_RE.sub(r"\1", text)
    text = _OPEN_BRACE_SPACE_RE.sub("{", text)
    return _CLOSE_BRACE_SPACE_RE.sub("}", text)


def _text_mode_argument_at(text: str, index: int) -> tuple[int, int, int] | None:
    if text[index] != "\\" or _is_escaped(text, index):
        return None

    command_end = index + 1
    while command_end < len(text) and text[command_end].isalpha():
        command_end += 1
    if command_end < len(text) and text[command_end] == "*":
        command_end += 1
    if text[index:command_end] not in _TEXT_MODE_COMMANDS:
        return None

    brace_start = command_end
    while brace_start < len(text) and text[brace_start] in " \t":
        brace_start += 1
    if brace_start >= len(text) or text[brace_start] != "{":
        return None

    brace_end = _find_balanced_brace_close(text, brace_start)
    if brace_end is None:
        return None
    return command_end, brace_start, brace_end


def _find_balanced_brace_close(text: str, opening: int) -> int | None:
    depth = 1
    cursor = opening + 1
    while cursor < len(text):
        if text[cursor] == "{" and not _is_escaped(text, cursor):
            depth += 1
        elif text[cursor] == "}" and not _is_escaped(text, cursor):
            depth -= 1
            if depth == 0:
                return cursor
        cursor += 1
    return None


def _locate_textual_blocks(
    content: CanonicalOcrContent,
) -> tuple[tuple[int, int, int, int, str], ...]:
    """Recover exact raw block ownership before changing character offsets."""

    spans: list[tuple[int, int, int, int, str]] = []
    cursor = 0
    for block in iter_ocr_page_blocks(content.borrow_blocks()):
        start = content.markdown.find(block.content, cursor)
        if start < 0:
            continue
        end = start + len(block.content)
        spans.append(
            (
                block.page_index,
                block.page_block_seq,
                start,
                end,
                block.raw_block["label"],
            )
        )
        cursor = end
    return tuple(spans)


def _merge_touching_spans(
    spans: Iterable[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return tuple(merged)


def _deletion_boundary_projection(source: str, normalized: str) -> tuple[int, ...]:
    """Map source boundaries through this normalizer's deletion-only edits."""

    projection = [0]
    normalized_cursor = 0
    for source_char in source:
        if (
            normalized_cursor < len(normalized)
            and source_char == normalized[normalized_cursor]
        ):
            normalized_cursor += 1
        projection.append(normalized_cursor)
    if normalized_cursor != len(normalized):
        raise ValueError("OCR normalization must only delete source characters.")
    return tuple(projection)


def _slash_math_delimiter_at(text: str, index: int) -> tuple[str, str] | None:
    if _is_escaped(text, index):
        return None
    if text.startswith(r"\(", index):
        return r"\(", r"\)"
    if text.startswith(r"\[", index):
        return r"\[", r"\]"
    return None


def _find_dollar_close(text: str, start: int, marker: str) -> int:
    cursor = start
    while True:
        cursor = text.find(marker, cursor)
        if cursor < 0:
            return -1
        if not _is_escaped(text, cursor):
            if marker == "$$" or not text.startswith("$$", cursor):
                return cursor
        cursor += len(marker)


def _is_escaped(text: str, index: int) -> bool:
    slash_count = 0
    cursor = index - 1
    while cursor >= 0 and text[cursor] == "\\":
        slash_count += 1
        cursor -= 1
    return slash_count % 2 == 1
