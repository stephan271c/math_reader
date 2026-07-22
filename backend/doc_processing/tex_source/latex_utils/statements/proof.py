"""Proof marker detection and statement/proof splitting heuristics.

Proof extraction is intentionally conservative: a marker only splits content
when non-empty statement text remains before it, and ignored spans let callers
mask math or structural regions before looking for proof-like words.
"""

from __future__ import annotations

import re

from doc_processing.latex_utils.statements.types import STATEMENT_DELIMITER_RE
from ..syntax.comments import is_position_commented

from ..syntax.spans import mask_spans, only_whitespace_or_comments

PROOF_MARKERS = (
    re.compile(r"\\begin\{proof\*?\}", re.IGNORECASE),
    re.compile(r"\\proof\b", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*proof\.?(?=\s|$)", re.IGNORECASE),
)


def find_first_proof_marker(
    text: str, start: int = 0, end: int | None = None
) -> int | None:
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


def split_statement_and_proof_with_offset(
    text: str,
    ignored_spans: list[tuple[int, int]] | None = None,
) -> tuple[str, str | None, int | None]:
    """Split text and return the proof marker offset in the original segment."""
    searchable = mask_spans(text, ignored_spans or [])
    cut = find_first_proof_marker(searchable)
    if cut is None:
        return text.strip(), None, None

    statement = text[:cut].strip()
    proof = text[cut:].strip()
    if not statement or not proof:
        return text.strip(), None, None
    return statement, proof, cut


def extract_trailing_proof(
    segment: str, ignored_spans: list[tuple[int, int]] | None = None
) -> str | None:
    """Return a proof only when it is preceded by whitespace or comments."""
    searchable = mask_spans(segment, ignored_spans or [])
    cut = find_first_proof_marker(searchable)
    if cut is None:
        return None
    prefix = segment[:cut]
    if ignored_spans:
        prefix = mask_spans(prefix, ignored_spans)
    if not only_whitespace_or_comments(prefix):
        return None
    proof = segment[cut:].strip()
    return proof or None


def extract_trailing_proof_with_offset(
    segment: str, ignored_spans: list[tuple[int, int]] | None = None
) -> tuple[str | None, int | None]:
    searchable = mask_spans(segment, ignored_spans or [])
    cut = find_first_proof_marker(searchable)
    if cut is None:
        return None, None
    prefix = segment[:cut]
    if ignored_spans:
        prefix = mask_spans(prefix, ignored_spans)
    if not only_whitespace_or_comments(prefix):
        return None, None
    proof = segment[cut:].strip()
    return (proof or None), cut


def line_has_statement_delimiter(line: str) -> bool:
    if not line.strip():
        return False
    if STATEMENT_DELIMITER_RE.search(line):
        return True
    return any(marker.search(line) for marker in PROOF_MARKERS)


__all__ = [
    "PROOF_MARKERS",
    "STATEMENT_DELIMITER_RE",
    "extract_trailing_proof",
    "extract_trailing_proof_with_offset",
    "find_first_proof_marker",
    "line_has_statement_delimiter",
    "split_statement_and_proof",
    "split_statement_and_proof_with_offset",
]
