"""Conservative provider-neutral normalization for admitted OCR Markdown."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from doc_processing.layout.artifacts.ocr_blocks import (
    is_textual_ocr_block,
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


@dataclass(frozen=True, slots=True)
class CanonicalOcrNormalizationResult:
    """One canonical OCR document and its exact source-boundary projection."""

    content: CanonicalOcrContent
    source_boundary_projection: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _MarkdownNormalizationResult:
    markdown: str
    source_boundary_projection: tuple[int, ...]


def normalize_ocr_math_whitespace(text: str, *, assume_math: bool = False) -> str:
    """Remove only insignificant horizontal TeX whitespace in recognized math.

    Markdown code spans are opaque. Ordinary prose, whitespace between symbols,
    explicit TeX spacing commands, and all line boundaries are preserved.
    """

    assumed_math_spans = ((0, len(text)),) if assume_math and text else ()
    return _normalize_document_math_whitespace(
        text,
        assumed_math_spans=assumed_math_spans,
    ).markdown


def _normalize_document_math_whitespace(
    text: str,
    *,
    assumed_math_spans: Iterable[tuple[int, int]],
) -> _MarkdownNormalizationResult:
    """Normalize one document and own every deletion-boundary decision."""

    deleted = bytearray(len(text))
    spans = iter(assumed_math_spans)
    assumed_span = next(spans, None)
    cursor = 0
    while cursor < len(text):
        while assumed_span is not None and assumed_span[1] <= cursor:
            assumed_span = next(spans, None)

        code_end = _code_span_end_at(text, cursor)
        if code_end is not None:
            cursor = code_end
            continue

        slash_delimiter = _slash_math_delimiter_at(text, cursor)
        if slash_delimiter is not None:
            opening, closing = slash_delimiter
            close = _find_slash_close(text, cursor + len(opening), closing)
            if close >= 0:
                _delete_math_body_whitespace(
                    text,
                    cursor + len(opening),
                    close,
                    deleted,
                )
                cursor = close + len(closing)
                continue

        if text[cursor] == "$" and not _is_escaped(text, cursor):
            marker = "$$" if text.startswith("$$", cursor) else "$"
            close = _find_dollar_close(text, cursor + len(marker), marker)
            if close >= 0:
                _delete_math_body_whitespace(
                    text,
                    cursor + len(marker),
                    close,
                    deleted,
                )
                cursor = close + len(marker)
                continue

        if assumed_span is not None and assumed_span[0] <= cursor < assumed_span[1]:
            transition = _next_document_context_transition(
                text,
                cursor,
                assumed_span[1],
            )
            _delete_math_body_whitespace(text, cursor, transition, deleted)
            cursor = transition
            continue

        cursor += 1

    return _materialize_deletion_normalization(text, deleted)


def _materialize_deletion_normalization(
    source: str,
    deleted: bytearray,
) -> _MarkdownNormalizationResult:
    normalized: list[str] = []
    projection = [0]
    normalized_offset = 0
    for index, char in enumerate(source):
        if not deleted[index]:
            normalized.append(char)
            normalized_offset += 1
        projection.append(normalized_offset)
    return _MarkdownNormalizationResult(
        markdown="".join(normalized),
        source_boundary_projection=tuple(projection),
    )


def _next_document_context_transition(text: str, start: int, end: int) -> int:
    """Find a code or math opener that the document scanner must own."""

    cursor = start
    while cursor < end:
        text_argument = _text_mode_argument_at(text, cursor)
        if text_argument is not None:
            _command_end, _brace_start, brace_end = text_argument
            cursor = brace_end + 1
            end = max(end, cursor)
            continue

        if _code_span_end_at(text, cursor) is not None:
            return cursor

        slash_delimiter = _slash_math_delimiter_at(text, cursor)
        if slash_delimiter is not None:
            opening, closing = slash_delimiter
            if _find_slash_close(text, cursor + len(opening), closing) >= 0:
                return cursor

        if text[cursor] == "$" and not _is_escaped(text, cursor):
            marker = "$$" if text.startswith("$$", cursor) else "$"
            if _find_dollar_close(text, cursor + len(marker), marker) >= 0:
                return cursor

        cursor += 1
    return end


def normalize_canonical_ocr_content(
    content: CanonicalOcrContent,
) -> CanonicalOcrContent:
    """Admit provider OCR through its one canonical normalization pass.

    ``OcrParseResult`` owns this boundary. Downstream application flows consume
    the admitted result without normalizing it again.
    """

    return normalize_canonical_ocr_content_with_projection(content).content


def normalize_canonical_ocr_content_with_projection(
    content: CanonicalOcrContent,
) -> CanonicalOcrNormalizationResult:
    """Run the same pass while retaining its exact recovery projection."""

    blocks = content.copy_blocks()
    block_spans = _locate_textual_blocks(content)
    formula_spans = _merge_touching_spans(
        (start, end)
        for _page_index, _block_index, start, end, label in block_spans
        if label == "formula"
    )
    assumed_math_spans = _prepare_assumed_math_spans(
        content.markdown,
        formula_spans,
    )
    # Block labels retain provider geometry ownership, but mixed labels do not
    # divide math syntax context. Explicit document delimiters remain authoritative;
    # formula spans only supply assumed-math context where delimiters do not.
    markdown_normalization = _normalize_document_math_whitespace(
        content.markdown,
        assumed_math_spans=assumed_math_spans,
    )
    normalized_markdown = markdown_normalization.markdown
    boundary_projection = markdown_normalization.source_boundary_projection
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

    return CanonicalOcrNormalizationResult(
        content=CanonicalOcrContent.from_owned(
            markdown=normalized_markdown,
            blocks=blocks,
        ),
        source_boundary_projection=boundary_projection,
    )


def _delete_math_body_whitespace(
    text: str,
    start: int,
    end: int,
    deleted: bytearray,
) -> None:
    segment_start = start
    cursor = start
    while cursor < end:
        code_end = _code_span_end_at(text, cursor)
        if code_end is not None:
            _delete_math_syntax_whitespace(text, segment_start, cursor, deleted)
            cursor = min(code_end, end)
            segment_start = cursor
            continue

        text_argument = _text_mode_argument_at(text, cursor)
        if text_argument is None or text_argument[2] >= end:
            cursor += 1
            continue

        command_end, brace_start, brace_end = text_argument
        _delete_math_syntax_whitespace(text, segment_start, cursor, deleted)
        _delete_horizontal_range(deleted, command_end, brace_start)
        _delete_text_payload_whitespace(
            text,
            brace_start + 1,
            brace_end,
            deleted,
        )
        cursor = brace_end + 1
        segment_start = cursor

    _delete_math_syntax_whitespace(text, segment_start, end, deleted)


def _delete_text_payload_whitespace(
    text: str,
    start: int,
    end: int,
    deleted: bytearray,
) -> None:
    """Normalize recognized nested TeX structure without rewriting prose."""

    cursor = start
    while cursor < end:
        code_end = _code_span_end_at(text, cursor)
        if code_end is not None:
            cursor = min(code_end, end)
            continue

        text_argument = _text_mode_argument_at(text, cursor)
        if text_argument is not None and text_argument[2] < end:
            command_end, brace_start, brace_end = text_argument
            _delete_horizontal_range(deleted, command_end, brace_start)
            _delete_text_payload_whitespace(
                text,
                brace_start + 1,
                brace_end,
                deleted,
            )
            cursor = brace_end + 1
            continue

        slash_delimiter = _slash_math_delimiter_at(text, cursor)
        if slash_delimiter is not None:
            opening, closing = slash_delimiter
            close = _find_slash_close(text, cursor + len(opening), closing)
            if 0 <= close < end:
                _delete_math_body_whitespace(
                    text,
                    cursor + len(opening),
                    close,
                    deleted,
                )
                cursor = close + len(closing)
                continue

        if text[cursor] == "$" and not _is_escaped(text, cursor):
            marker = "$$" if text.startswith("$$", cursor) else "$"
            close = _find_dollar_close(text, cursor + len(marker), marker)
            if 0 <= close < end:
                _delete_math_body_whitespace(
                    text,
                    cursor + len(marker),
                    close,
                    deleted,
                )
                cursor = close + len(marker)
                continue

        command_end = _command_before_braced_argument(text, cursor)
        if command_end is not None:
            brace_start = command_end
            while brace_start < end and text[brace_start] in " \t":
                brace_start += 1
            if brace_start < end and text[brace_start] == "{":
                _delete_horizontal_range(deleted, command_end, brace_start)
                cursor = brace_start + 1
                continue

        cursor += 1


def _delete_horizontal_range(deleted: bytearray, start: int, end: int) -> None:
    deleted[start:end] = b"\x01" * (end - start)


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


def _delete_math_syntax_whitespace(
    text: str,
    start: int,
    end: int,
    deleted: bytearray,
) -> None:
    segment = text[start:end]
    for match in _COMMAND_ARGUMENT_SPACE_RE.finditer(segment):
        command_end = start + match.end(1)
        _delete_horizontal_range(deleted, command_end, start + match.end())
    for match in _SCRIPT_SPACE_RE.finditer(segment):
        operator_start, operator_end = match.span(1)
        _delete_horizontal_range(
            deleted,
            start + match.start(),
            start + operator_start,
        )
        _delete_horizontal_range(
            deleted,
            start + operator_end,
            start + match.end(),
        )
    for match in _OPEN_BRACE_SPACE_RE.finditer(segment):
        _delete_horizontal_range(
            deleted,
            start + match.start() + 1,
            start + match.end(),
        )
    for match in _CLOSE_BRACE_SPACE_RE.finditer(segment):
        _delete_horizontal_range(
            deleted,
            start + match.start(),
            start + match.end() - 1,
        )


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
        code_end = _code_span_end_at(text, cursor)
        if code_end is not None:
            cursor = code_end
            continue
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
    """Best-effort locate raw block ownership before changing character offsets.

    Provider blocks need not occur verbatim in Markdown, so only blocks found in
    forward document order participate in exact pass-owned projection.
    """

    spans: list[tuple[int, int, int, int, str]] = []
    cursor = 0
    for page_index, page in enumerate(content.borrow_blocks()):
        for block_index, block in enumerate(page):
            if not is_textual_ocr_block(block):
                continue
            block_content = block["content"]
            start = content.markdown.find(block_content, cursor)
            if start < 0:
                continue
            end = start + len(block_content)
            spans.append(
                (
                    page_index,
                    block_index,
                    start,
                    end,
                    block["label"],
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


def _prepare_assumed_math_spans(
    text: str,
    formula_spans: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    """Expand sorted formula spans using one forward text-command scan."""

    text_arguments = _text_mode_argument_spans(text)
    argument_cursor = 0
    active_arguments: list[tuple[int, int, int]] = []
    expanded: list[tuple[int, int]] = []
    for start, end in formula_spans:
        while (
            argument_cursor < len(text_arguments)
            and text_arguments[argument_cursor][1] < start
        ):
            argument = text_arguments[argument_cursor]
            while active_arguments and active_arguments[-1][2] < argument[0]:
                active_arguments.pop()
            active_arguments.append(argument)
            argument_cursor += 1
        while active_arguments and active_arguments[-1][2] < start:
            active_arguments.pop()

        enclosing = None
        if active_arguments:
            # Nested text commands remain inside their outer text-mode owner.
            command_start, brace_start, brace_end = active_arguments[0]
            if brace_start < start:
                enclosing = (command_start, brace_end + 1)
        expanded.append(
            _expand_assumed_math_span(
                text,
                start,
                end,
                enclosing_text_argument=enclosing,
            )
        )
    return _merge_touching_spans(expanded)


def _text_mode_argument_spans(text: str) -> tuple[tuple[int, int, int], ...]:
    """Discover complete text-command arguments in one forward document pass."""

    arguments: list[list[int]] = []
    brace_stack: list[int | None] = []
    cursor = 0
    while cursor < len(text):
        code_end = _code_span_end_at(text, cursor)
        if code_end is not None:
            cursor = code_end
            continue
        char = text[cursor]
        if char == "{" and not _is_escaped(text, cursor):
            command_end = cursor
            while command_end > 0 and text[command_end - 1] in " \t":
                command_end -= 1
            command_start = _command_ending_at(text, command_end)
            if (
                command_start is not None
                and text[command_start:command_end] in _TEXT_MODE_COMMANDS
            ):
                arguments.append([command_start, cursor, -1])
                brace_stack.append(len(arguments) - 1)
            else:
                brace_stack.append(None)
        elif char == "}" and not _is_escaped(text, cursor) and brace_stack:
            argument_index = brace_stack.pop()
            if argument_index is not None:
                arguments[argument_index][2] = cursor
        cursor += 1
    return tuple(
        (command_start, brace_start, brace_end)
        for command_start, brace_start, brace_end in arguments
        if brace_end >= 0
    )


def _expand_assumed_math_span(
    text: str,
    start: int,
    end: int,
    *,
    enclosing_text_argument: tuple[int, int] | None,
) -> tuple[int, int]:
    """Include only structural syntax that continues across a formula boundary."""

    if enclosing_text_argument is not None:
        command_start, argument_end = enclosing_text_argument
        if end <= argument_end:
            return enclosing_text_argument
        _suffix_start, expanded_end = _expand_assumed_math_span(
            text,
            argument_end,
            end,
            enclosing_text_argument=None,
        )
        return command_start, expanded_end

    expanded_start = start
    first = start
    while first < end and text[first] in " \t":
        first += 1

    before = first
    while before > 0 and text[before - 1] in " \t":
        before -= 1
    previous = text[before - 1] if before > 0 else ""

    if first < end and text[first] in "_^}":
        expanded_start = before
    elif previous in "_^":
        expanded_start = before - 1
        while expanded_start > 0 and text[expanded_start - 1] in " \t":
            expanded_start -= 1
    elif first < end and text[first] == "{":
        expanded_start = _opening_brace_context_start(text, first)
    elif previous == "{":
        expanded_start = _opening_brace_context_start(text, before - 1)

    expanded_end = end
    last = end
    while last > start and text[last - 1] in " \t":
        last -= 1

    after = end
    while after < len(text) and text[after] in " \t":
        after += 1
    following = text[after] if after < len(text) else ""

    if first == end and following == "{":
        context_start = _opening_brace_context_start(text, after)
        brace_close = _find_balanced_brace_close(text, after)
        if context_start < start and brace_close is not None:
            return context_start, brace_close + 1

    if last > start and text[last - 1] in "_^":
        operand_end = _script_operand_end(text, last - 1)
        if operand_end is not None:
            expanded_end = operand_end
    elif last > start and text[last - 1] == "{":
        brace_close = _find_balanced_brace_close(text, last - 1)
        if brace_close is not None:
            expanded_end = brace_close + 1
    elif following == "}":
        expanded_end = after + 1
    elif following in ("_", "^"):
        operand_end = _script_operand_end(text, after)
        if operand_end is not None:
            expanded_end = operand_end
    elif following == "{" and (
        (last > start and text[last - 1] in "_^")
        or _command_ending_at(text, last) is not None
    ):
        brace_close = _find_balanced_brace_close(text, after)
        if brace_close is not None:
            expanded_end = brace_close + 1

    return expanded_start, expanded_end


def _script_operand_end(text: str, operator: int) -> int | None:
    """Return the end of one immediate braced or unbraced script operand."""

    operand = operator + 1
    while operand < len(text) and text[operand] in " \t":
        operand += 1
    if operand >= len(text) or text[operand] in "\r\n":
        return None
    if text[operand] == "{" and not _is_escaped(text, operand):
        brace_close = _find_balanced_brace_close(text, operand)
        return None if brace_close is None else brace_close + 1
    if text[operand] != "\\":
        return operand + 1

    command_end = operand + 1
    if command_end < len(text) and text[command_end].isalpha():
        while command_end < len(text) and text[command_end].isalpha():
            command_end += 1
        if command_end < len(text) and text[command_end] == "*":
            command_end += 1
    elif command_end < len(text):
        command_end += 1
    return command_end


def _opening_brace_context_start(text: str, brace_start: int) -> int:
    """Include a command or script structurally joined to an opening brace."""

    before = brace_start
    while before > 0 and text[before - 1] in " \t":
        before -= 1
    command_start = _command_ending_at(text, before)
    if command_start is not None:
        return command_start
    if before > 0 and text[before - 1] in ("_", "^"):
        operator_start = before - 1
        while operator_start > 0 and text[operator_start - 1] in " \t":
            operator_start -= 1
        return operator_start
    return brace_start


def _command_ending_at(text: str, end: int) -> int | None:
    """Return a TeX command start when one ends at ``end``."""

    cursor = end
    if cursor > 0 and text[cursor - 1] == "*":
        cursor -= 1
    command_end = cursor
    while cursor > 0 and text[cursor - 1].isalpha():
        cursor -= 1
    if cursor == command_end or cursor == 0 or text[cursor - 1] != "\\":
        return None
    command_start = cursor - 1
    if _is_escaped(text, command_start):
        return None
    return command_start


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
    while cursor < len(text):
        code_end = _code_span_end_at(text, cursor)
        if code_end is not None:
            cursor = code_end
            continue
        if text.startswith(marker, cursor) and not _is_escaped(text, cursor):
            if marker == "$$" or not text.startswith("$$", cursor):
                return cursor
        cursor += 1
    return -1


def _find_slash_close(text: str, start: int, closing: str) -> int:
    cursor = start
    while cursor < len(text):
        code_end = _code_span_end_at(text, cursor)
        if code_end is not None:
            cursor = code_end
            continue
        if text.startswith(closing, cursor) and not _is_escaped(text, cursor):
            return cursor
        cursor += 1
    return -1


def _code_span_end_at(text: str, index: int) -> int | None:
    if text[index] != "`":
        return None
    run_end = index + 1
    while run_end < len(text) and text[run_end] == "`":
        run_end += 1
    marker = text[index:run_end]
    close = text.find(marker, run_end)
    if close < 0:
        return len(text)
    return close + len(marker)


def _is_escaped(text: str, index: int) -> bool:
    slash_count = 0
    cursor = index - 1
    while cursor >= 0 and text[cursor] == "\\":
        slash_count += 1
        cursor -= 1
    return slash_count % 2 == 1
