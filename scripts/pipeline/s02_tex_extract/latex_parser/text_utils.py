"""Low-level text helpers used by statement parsing components."""

from __future__ import annotations

import re

from .constants import END_COMMAND_TO_ENV, PROOF_MARKERS, STATEMENT_DELIMITER_RE


def _has_unescaped_percent(text: str) -> bool:
    for idx, ch in enumerate(text):
        if ch != "%":
            continue
        backslashes = 0
        scan = idx - 1
        while scan >= 0 and text[scan] == "\\":
            backslashes += 1
            scan -= 1
        if backslashes % 2 == 0:
            return True
    return False


def is_position_commented(text: str, pos: int) -> bool:
    line_start = text.rfind("\n", 0, pos) + 1
    prefix = text[line_start:pos]
    return _has_unescaped_percent(prefix)


def normalize_shorthand_env_endings(tex_content: str) -> str:
    normalized = tex_content
    for command, env_name in END_COMMAND_TO_ENV.items():
        pattern = re.compile(rf"\\{re.escape(command)}\b")
        replacements: list[tuple[int, int, str]] = []
        for match in pattern.finditer(normalized):
            if is_position_commented(normalized, match.start()):
                continue
            replacements.append((match.start(), match.end(), rf"\end{{{env_name}}}"))

        if not replacements:
            continue

        parts: list[str] = []
        cursor = 0
        for start, end, replacement in replacements:
            parts.append(normalized[cursor:start])
            parts.append(replacement)
            cursor = end
        parts.append(normalized[cursor:])
        normalized = "".join(parts)

    return normalized


def find_first_proof_marker(text: str, start: int = 0, end: int | None = None) -> int | None:
    end_pos = len(text) if end is None else end
    first_pos: int | None = None
    for marker in PROOF_MARKERS:
        for match in marker.finditer(text, start, end_pos):
            pos = match.start()
            if is_position_commented(text, pos):
                continue
            if first_pos is None or pos < first_pos:
                first_pos = pos
    return first_pos


def split_statement_and_proof(text: str) -> tuple[str, str | None]:
    cut = find_first_proof_marker(text)
    if cut is None:
        return text.strip(), None

    statement = text[:cut].strip()
    proof = text[cut:].strip()
    if not statement or not proof:
        return text.strip(), None
    return statement, proof


def split_statement_and_proof_with_offset(text: str) -> tuple[str, str | None, int | None]:
    cut = find_first_proof_marker(text)
    if cut is None:
        return text.strip(), None, None

    statement = text[:cut].strip()
    proof = text[cut:].strip()
    if not statement or not proof:
        return text.strip(), None, None
    return statement, proof, cut


def _only_whitespace_or_comments(text: str) -> bool:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("%"):
            continue
        return False
    return True


def extract_trailing_proof(segment: str) -> str | None:
    cut = find_first_proof_marker(segment)
    if cut is None:
        return None
    if not _only_whitespace_or_comments(segment[:cut]):
        return None
    proof = segment[cut:].strip()
    return proof or None


def extract_trailing_proof_with_offset(segment: str) -> tuple[str | None, int | None]:
    cut = find_first_proof_marker(segment)
    if cut is None:
        return None, None
    if not _only_whitespace_or_comments(segment[:cut]):
        return None, None
    proof = segment[cut:].strip()
    return (proof or None), cut


def _line_positions(text: str) -> tuple[list[str], list[int]]:
    lines = text.split("\n")
    positions: list[int] = []
    cumulative = 0
    for line in lines:
        positions.append(cumulative)
        cumulative += len(line) + 1
    return lines, positions


def _line_number_from_pos(line_positions: list[int], pos: int) -> int:
    for i, line_pos in enumerate(line_positions):
        if line_pos > pos:
            return i
    return len(line_positions)


def _span_overlaps(spans: list[tuple[int, int]], start: int, end: int) -> bool:
    for s_start, s_end in spans:
        if start < s_end and s_start < end:
            return True
    return False


def _sanitize_line_context(line: str | None) -> str:
    if line is None:
        return ""
    return line.strip()


def _line_has_statement_delimiter(line: str) -> bool:
    if not line.strip():
        return False
    if STATEMENT_DELIMITER_RE.search(line):
        return True
    return any(marker.search(line) for marker in PROOF_MARKERS)


def _extract_line_context(lines: list[str], line_number: int) -> dict[str, str]:
    idx = line_number - 1
    prev_line = lines[idx - 1] if idx - 1 >= 0 else None
    curr_line = lines[idx] if 0 <= idx < len(lines) else ""
    next_line = lines[idx + 1] if idx + 1 < len(lines) else None

    if prev_line is not None and _line_has_statement_delimiter(prev_line):
        prev_line = ""
    if next_line is not None and _line_has_statement_delimiter(next_line):
        next_line = ""

    return {
        "prev": _sanitize_line_context(prev_line),
        "line": _sanitize_line_context(curr_line),
        "next": _sanitize_line_context(next_line),
    }
