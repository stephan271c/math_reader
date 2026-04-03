"""Detection of non-math label scopes and objects."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from backend.latex_utils.reference_normalization import normalize_reference_label_canonical
from backend.latex_utils.statement_text import extract_line_context, is_position_commented, line_number_from_pos, line_positions

from .constants import (
    FIGURE_CONTEXT_RE,
    ITEM_CONTEXT_RE,
    LABEL_RE,
    NON_MATH_LABEL_PREFIXES,
    NON_MATH_REASON_PRIORITY,
    SECTION_CONTEXT_RE,
    TABLE_CONTEXT_RE,
)


def _has_prefix_boundary(label: str, prefix: str) -> bool:
    if label == prefix:
        return True
    if not label.startswith(prefix):
        return False
    next_idx = len(prefix)
    if next_idx >= len(label):
        return True
    return label[next_idx] in {":", ".", "_", "-"} or label[next_idx].isdigit()


def _non_math_reason_from_context(label: str, context: str) -> str | None:
    if FIGURE_CONTEXT_RE.search(context):
        return "figure"
    if TABLE_CONTEXT_RE.search(context):
        return "table"
    if SECTION_CONTEXT_RE.search(context):
        return "section"
    if ITEM_CONTEXT_RE.search(context):
        return "item"

    compact = label.lower()
    for reason, prefixes in NON_MATH_LABEL_PREFIXES.items():
        if any(_has_prefix_boundary(compact, prefix) for prefix in prefixes):
            return reason
    return None


def collect_non_math_label_scopes(tex_contents: dict[str, str]) -> dict[str, str]:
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
            reason = _non_math_reason_from_context(normalized_label, context)
            if not reason:
                continue

            current = scopes.get(normalized_label)
            if current is None:
                scopes[normalized_label] = reason
                continue

            if NON_MATH_REASON_PRIORITY[reason] < NON_MATH_REASON_PRIORITY[current]:
                scopes[normalized_label] = reason

    return scopes


def collect_non_math_label_objects(tex_contents: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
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
            reason = _non_math_reason_from_context(normalized_label, context)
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
                    "line_number": line_number,
                    "line_context": extract_line_context(lines, line_number),
                    "content_excerpt": context.strip()[:220],
                }
            )

    return objects
