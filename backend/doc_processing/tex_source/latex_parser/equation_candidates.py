"""Extraction of standalone equation reference candidates.

Candidates are potential reference targets outside extracted statement/proof
spans. They preserve source offsets and TeX labels so the reference resolver can
choose between statement targets, equation targets, and unresolved mentions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from doc_processing.latex_utils.references.commands import LABEL_RE
from doc_processing.latex_utils.references.normalization import (
    SourceLabelKey,
    normalize_reference_label_canonical,
    normalize_source_label_key,
)
from doc_processing.latex_utils.references.parsing import TAG_RE, parse_equation_labels
from ..latex_utils.statements.context import (
    extract_line_context,
    line_number_from_pos,
    line_positions,
)
from ..latex_utils.syntax.environments import LatexDocumentScan, scan_latex_document
from ..latex_utils.syntax.math_spans import EQUATION_ENV_NAMES
from ..latex_utils.syntax.spans import span_overlaps
from .reference_object_facts import ParsedReferenceObjectFact


def extract_equation_candidates(
    tex_content: str,
    source_file: str,
    source_file_rel: str | None,
    blocked_spans: list[tuple[int, int]],
    aux_label_to_number: Mapping[SourceLabelKey, str],
    raw_tex_content: str | None = None,
    normalized_to_raw: tuple[int, ...] | None = None,
    raw_lines: Sequence[str] | None = None,
    raw_line_starts: Sequence[int] | None = None,
    structural_scan: LatexDocumentScan | None = None,
) -> list[ParsedReferenceObjectFact]:
    """Collect labelled or numbered equation environments outside blocked spans."""
    raw_text = raw_tex_content if raw_tex_content is not None else tex_content
    raw_boundaries = normalized_to_raw or tuple(range(len(tex_content) + 1))
    if len(raw_boundaries) != len(tex_content) + 1:
        raise ValueError("normalized-to-raw boundary map has the wrong length")
    if raw_lines is None or raw_line_starts is None:
        lines, line_positions_index = line_positions(raw_text)
    else:
        lines = raw_lines
        line_positions_index = raw_line_starts

    candidates: list[ParsedReferenceObjectFact] = []
    canonical_source_file_rel = source_file_rel or source_file
    scan = structural_scan or scan_latex_document(tex_content, EQUATION_ENV_NAMES)
    accepted_equation_spans: list[tuple[int, int]] = []
    for env in scan.environments:
        start, end = env.start, env.end
        if env.base_name not in EQUATION_ENV_NAMES:
            continue
        if span_overlaps(blocked_spans, start, end):
            continue
        if any(
            outer_start <= start and end <= outer_end
            for outer_start, outer_end in accepted_equation_spans
        ):
            continue
        accepted_equation_spans.append((start, end))

        body = env.body(tex_content)
        labels: list[SourceLabelKey] = []
        for raw_label in LABEL_RE.findall(body):
            normalized = normalize_source_label_key(raw_label)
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

        # Prefer author-visible tags and compiled aux numbers; parsed numeric
        # labels are a fallback for source that cannot be compiled.
        if not display_numbers:
            for eq_label in parse_equation_labels(
                body,
                normalize_reference_label_fn=normalize_reference_label_canonical,
            ):
                if eq_label not in display_numbers:
                    display_numbers.append(eq_label)

        if not labels and not display_numbers:
            continue

        raw_start = raw_boundaries[start]
        raw_end = raw_boundaries[end]
        raw_body_start = raw_boundaries[env.body_start]
        raw_body_end = raw_boundaries[env.body_end]
        stmt_line = line_number_from_pos(line_positions_index, raw_start)
        line_context = extract_line_context(lines, stmt_line)

        candidates.append(
            ParsedReferenceObjectFact(
                target_kind="equation",
                semantic_id=(
                    f"equation:{canonical_source_file_rel}:{raw_start}:{raw_end}"
                ),
                source_file_rel=canonical_source_file_rel,
                raw_tex=raw_text[raw_start:raw_end],
                char_span=(raw_start, raw_end),
                line_span=(
                    stmt_line,
                    line_number_from_pos(line_positions_index, raw_end),
                ),
                latex_labels=tuple(labels),
                display_numbers=tuple(display_numbers),
                content_excerpt=raw_text[raw_body_start:raw_body_end].strip()[:220],
                line_context=line_context,
            )
        )

    return candidates
