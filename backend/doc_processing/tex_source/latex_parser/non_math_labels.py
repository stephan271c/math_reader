"""Detection of non-math label scopes and objects.

Labels that look like sections, figures, tables, or bibliography-adjacent
objects are classified separately from math targets. They are still indexed so
reference policies can either suppress them in math-only mode or expose them as
explicit non-math reference objects.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from doc_processing.latex_utils.references.commands import LABEL_RE
from doc_processing.latex_utils.references.labels import (
    NON_MATH_REASON_PRIORITY,
    NonMathLabelKind,
    infer_non_math_label_reason,
)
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


def collect_non_math_label_scopes(
    tex_contents: dict[str, str],
) -> dict[str, NonMathLabelKind]:
    """Classify canonical labels that should not resolve as math by default."""
    scopes: dict[str, NonMathLabelKind] = {}
    for content in tex_contents.values():
        for match in LABEL_RE.finditer(content):
            if is_position_commented(content, match.start()):
                continue
            normalized_label = normalize_source_label_key(match.group(1))
            if not normalized_label:
                continue
            window_start = max(0, match.start() - 220)
            window_end = min(len(content), match.end() + 220)
            context = content[window_start:window_end]
            reason = infer_non_math_label_reason(normalized_label, context)
            if not reason:
                continue

            current = scopes.get(normalized_label)
            if current is None:
                scopes[normalized_label] = reason
                continue

            # The same label can appear in generated or included files; keep the
            # most specific non-math reason so policy checks stay deterministic.
            if NON_MATH_REASON_PRIORITY[reason] < NON_MATH_REASON_PRIORITY[current]:
                scopes[normalized_label] = reason

    return scopes


def collect_non_math_label_objects(
    tex_contents: dict[str, str],
    *,
    source_lines: Mapping[str, Sequence[str]] | None = None,
    source_line_starts: Mapping[str, Sequence[int]] | None = None,
) -> list[ParsedReferenceObjectFact]:
    """Collect non-math label targets with source context for optional linking."""
    objects: list[ParsedReferenceObjectFact] = []
    seen: set[tuple[str, str, int, str]] = set()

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

            window_start = max(0, match.start() - 220)
            window_end = min(len(content), match.end() + 220)
            context = content[window_start:window_end]
            reason = infer_non_math_label_reason(normalized_label, context)
            if not reason:
                continue

            line_number = line_number_from_pos(line_positions_index, match.start())
            key = (normalized_label, source_file_rel, line_number, reason)
            if key in seen:
                continue
            seen.add(key)

            objects.append(
                ParsedReferenceObjectFact(
                    target_kind=reason,
                    semantic_id=(
                        f"{reason}:{source_file_rel}:{match.start()}:{match.end()}"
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

    return objects
