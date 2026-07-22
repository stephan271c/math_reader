"""Detection of non-math label scopes and objects.

Labels that look like sections, figures, tables, or bibliography-adjacent
objects are classified separately from math targets. They are still indexed so
reference policies can either suppress them in math-only mode or expose them as
explicit non-math reference objects.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from doc_processing.latex_utils.references.commands import LABEL_RE
from doc_processing.latex_utils.references.labels import (
    NON_MATH_REASON_PRIORITY,
    infer_non_math_label_reason,
)
from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
)
from ..latex_utils.syntax.comments import is_position_commented

from ..latex_utils.statements.context import (
    extract_line_context,
    line_number_from_pos,
    line_positions,
)


def collect_non_math_label_scopes(tex_contents: dict[str, str]) -> dict[str, str]:
    """Classify canonical labels that should not resolve as math by default."""
    scopes: dict[str, str] = {}
    for content in tex_contents.values():
        for match in LABEL_RE.finditer(content):
            if is_position_commented(content, match.start()):
                continue
            normalized_label = normalize_reference_label_canonical(match.group(1))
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
) -> dict[str, list[dict[str, Any]]]:
    """Collect non-math label targets with source context for optional linking."""
    objects: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str, int, str]] = set()

    for source_file_rel, content in tex_contents.items():
        source_file = Path(source_file_rel).name
        lines, line_positions_index = line_positions(content)
        for match in LABEL_RE.finditer(content):
            if is_position_commented(content, match.start()):
                continue
            normalized_label = normalize_reference_label_canonical(match.group(1))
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

            objects[normalized_label].append(
                {
                    "object_type": reason,
                    "latex_label": normalized_label,
                    "source_file": source_file,
                    "source_file_rel": source_file_rel,
                    "char_start": match.start(),
                    "char_end": match.end(),
                    "line_number": line_number,
                    "line_context": extract_line_context(lines, line_number),
                    "content_excerpt": context.strip()[:220],
                }
            )

    return objects
