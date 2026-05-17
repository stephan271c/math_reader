"""Extraction of standalone equation reference candidates."""

from __future__ import annotations

from typing import Any

from doc_processing.latex_utils.core import LABEL_RE
from doc_processing.latex_utils.grammar import EQUATION_ENV_PATTERN, TAG_RE
from doc_processing.latex_utils.reference_normalization import (
    normalize_reference_label_canonical,
)
from doc_processing.latex_utils.reference_parsing import parse_equation_labels
from doc_processing.latex_utils.statement_text import (
    extract_line_context,
    is_position_commented,
    line_number_from_pos,
    line_positions,
)


def _span_overlaps(spans: list[tuple[int, int]], start: int, end: int) -> bool:
    for s_start, s_end in spans:
        if start < s_end and s_start < end:
            return True
    return False


def extract_equation_candidates(
    tex_content: str,
    source_file: str,
    source_file_rel: str | None,
    blocked_spans: list[tuple[int, int]],
    aux_label_to_number: dict[str, str],
) -> list[dict[str, Any]]:
    lines, line_positions_index = line_positions(tex_content)

    def line_number(pos: int) -> int:
        return line_number_from_pos(line_positions_index, pos)

    candidates: list[dict[str, Any]] = []
    canonical_source_file_rel = source_file_rel or source_file
    for match in EQUATION_ENV_PATTERN.finditer(tex_content):
        start, end = match.start(), match.end()
        if is_position_commented(tex_content, start):
            continue
        if _span_overlaps(blocked_spans, start, end):
            continue

        body = match.group("body")
        labels: list[str] = []
        for raw_label in LABEL_RE.findall(body):
            normalized = normalize_reference_label_canonical(raw_label)
            if normalized and normalized not in labels:
                labels.append(normalized)

        display_numbers: list[str] = []
        for raw_tag in TAG_RE.findall(body):
            normalized = normalize_reference_label_canonical(raw_tag)
            if normalized and normalized not in display_numbers:
                display_numbers.append(normalized)

        for label in labels:
            mapped = normalize_reference_label_canonical(aux_label_to_number.get(label))
            if mapped and mapped not in display_numbers:
                display_numbers.append(mapped)

        if not display_numbers:
            for eq_label in parse_equation_labels(
                body,
                normalize_reference_label_fn=normalize_reference_label_canonical,
            ):
                if eq_label not in display_numbers:
                    display_numbers.append(eq_label)

        if not labels and not display_numbers:
            continue

        stmt_line = line_number(start)
        line_context = extract_line_context(lines, stmt_line)

        candidates.append(
            {
                "source_file": source_file,
                "source_file_rel": canonical_source_file_rel,
                "char_start": start,
                "char_end": end,
                "line_number": stmt_line,
                "display_numbers": display_numbers,
                "latex_labels": labels,
                "content_excerpt": body.strip()[:220],
                "line_context": line_context,
            }
        )

    return candidates
