"""Global raw label index helpers.

This index is intentionally broad: every uncommented label is recorded as a
fallback target, while typed math and non-math objects are built by narrower
collectors before reference resolution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from doc_processing.latex_utils.references.commands import LABEL_RE
from doc_processing.latex_utils.references.normalization import (
    normalize_source_label_key,
)
from ..latex_utils.syntax.comments import is_position_commented

from ..latex_utils.statements.context import (
    extract_line_context,
    line_number_from_pos,
    line_positions,
)
from .reference_object_facts import ParsedReferenceObjectFact


def build_global_label_index(
    tex_contents: dict[str, str],
    *,
    source_lines: Mapping[str, Sequence[str]] | None = None,
    source_line_starts: Mapping[str, Sequence[int]] | None = None,
) -> list[ParsedReferenceObjectFact]:
    """Index all \\label definitions across source files by canonical key."""
    facts: list[ParsedReferenceObjectFact] = []
    seen: set[tuple[str, str, int]] = set()

    for source_file_rel, content in tex_contents.items():
        lines = source_lines.get(source_file_rel) if source_lines is not None else None
        line_positions_index = (
            source_line_starts.get(source_file_rel)
            if source_line_starts is not None
            else None
        )
        if lines is None or line_positions_index is None:
            lines, line_positions_index = line_positions(content)
        for match in LABEL_RE.finditer(content):
            if is_position_commented(content, match.start()):
                continue

            normalized_label = normalize_source_label_key(match.group(1))
            if not normalized_label:
                continue

            line_number = line_number_from_pos(line_positions_index, match.start())
            dedupe_key = (normalized_label, source_file_rel, line_number)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)

            window_start = max(0, match.start() - 220)
            window_end = min(len(content), match.end() + 220)
            context = content[window_start:window_end]

            facts.append(
                ParsedReferenceObjectFact(
                    target_kind="label",
                    semantic_id=(
                        f"label:{source_file_rel}:{match.start()}:{match.end()}"
                    ),
                    source_file_rel=source_file_rel,
                    raw_tex=content[match.start() : match.end()],
                    char_span=(match.start(), match.end()),
                    line_span=(line_number, line_number),
                    latex_labels=(normalized_label,),
                    line_context=extract_line_context(lines, line_number),
                    content_excerpt=context.strip()[:220],
                )
            )

    return facts
