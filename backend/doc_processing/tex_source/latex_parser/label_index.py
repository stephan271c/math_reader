"""Global raw label index helpers.

This index is intentionally broad: every uncommented label is recorded as a
fallback target, while typed math and non-math objects are built by narrower
collectors before reference resolution.
"""

from __future__ import annotations

from collections.abc import Sequence

from .label_occurrences import RawLabelOccurrence
from .reference_object_facts import ParsedReferenceObjectFact


def build_global_label_index(
    occurrences: Sequence[RawLabelOccurrence],
) -> list[ParsedReferenceObjectFact]:
    """Index all \\label definitions across source files by canonical key."""
    facts: list[ParsedReferenceObjectFact] = []
    seen: set[tuple[str, str, int]] = set()

    for occurrence in occurrences:
        dedupe_key = (
            occurrence.source_label,
            occurrence.source_file_rel,
            occurrence.line_number,
        )
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        start, end = occurrence.char_span
        facts.append(
            ParsedReferenceObjectFact(
                target_kind="label",
                semantic_id=f"label:{occurrence.source_file_rel}:{start}:{end}",
                source_file_rel=occurrence.source_file_rel,
                raw_tex=occurrence.raw_tex,
                char_span=occurrence.char_span,
                line_span=(occurrence.line_number, occurrence.line_number),
                latex_labels=(occurrence.source_label,),
                line_context=occurrence.line_context,
                content_excerpt=occurrence.content_excerpt,
            )
        )

    return facts
