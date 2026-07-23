"""Detection of non-math label scopes and objects.

Labels that look like sections, figures, tables, or bibliography-adjacent
objects are classified separately from math targets. They are still indexed so
reference policies can either suppress them in math-only mode or expose them as
explicit non-math reference objects.
"""

from __future__ import annotations

from collections.abc import Sequence

from doc_processing.latex_utils.references.labels import (
    NON_MATH_REASON_PRIORITY,
    NonMathLabelKind,
)
from .label_occurrences import RawLabelOccurrence
from .reference_object_facts import ParsedReferenceObjectFact


def collect_non_math_label_scopes(
    occurrences: Sequence[RawLabelOccurrence],
) -> dict[str, NonMathLabelKind]:
    """Classify canonical labels that should not resolve as math by default."""
    scopes: dict[str, NonMathLabelKind] = {}
    for occurrence in occurrences:
        reason = occurrence.non_math_reason
        if reason is None:
            continue
        current = scopes.get(occurrence.source_label)
        if current is None:
            scopes[occurrence.source_label] = reason
            continue

        # The same label can appear in generated or included files; keep the
        # most specific non-math reason so policy checks stay deterministic.
        if NON_MATH_REASON_PRIORITY[reason] < NON_MATH_REASON_PRIORITY[current]:
            scopes[occurrence.source_label] = reason

    return scopes


def collect_non_math_label_objects(
    occurrences: Sequence[RawLabelOccurrence],
) -> list[ParsedReferenceObjectFact]:
    """Collect non-math label targets with source context for optional linking."""
    objects: list[ParsedReferenceObjectFact] = []
    seen: set[tuple[str, str, int, str]] = set()

    for occurrence in occurrences:
        reason = occurrence.non_math_reason
        if reason is None:
            continue
        key = (
            occurrence.source_label,
            occurrence.source_file_rel,
            occurrence.line_number,
            reason,
        )
        if key in seen:
            continue
        seen.add(key)

        start, end = occurrence.char_span
        objects.append(
            ParsedReferenceObjectFact(
                target_kind=reason,
                semantic_id=(f"{reason}:{occurrence.source_file_rel}:{start}:{end}"),
                source_file_rel=occurrence.source_file_rel,
                raw_tex=occurrence.raw_tex,
                char_span=occurrence.char_span,
                line_span=(occurrence.line_number, occurrence.line_number),
                latex_labels=(occurrence.source_label,),
                line_context=occurrence.line_context,
                content_excerpt=occurrence.content_excerpt,
            )
        )

    return objects
