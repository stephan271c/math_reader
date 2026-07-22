"""Global raw label index helpers.

This index is intentionally broad: every uncommented label is recorded as a
fallback target, while typed math and non-math objects are built by narrower
collectors before reference resolution.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from doc_processing.latex_utils.references.commands import LABEL_RE
from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
)
from ..latex_utils.syntax.comments import is_position_commented

from ..latex_utils.statements.context import (
    extract_line_context,
    line_number_from_pos,
    line_positions,
)


def build_global_label_index(
    tex_contents: dict[str, str],
) -> dict[str, list[dict[str, Any]]]:
    """Index all \\label definitions across source files by canonical key."""
    index: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str, int]] = set()

    for source_file_rel, content in tex_contents.items():
        source_file = Path(source_file_rel).name
        lines, line_positions_index = line_positions(content)
        for match in LABEL_RE.finditer(content):
            if is_position_commented(content, match.start()):
                continue

            normalized_label = normalize_reference_label_canonical(match.group(1))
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

            index[normalized_label].append(
                {
                    "object_type": "label",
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

    return index
