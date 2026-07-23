"""One raw-source discovery pass for reusable LaTeX label facts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from doc_processing.latex_utils.references.commands import LABEL_RE
from doc_processing.latex_utils.references.labels import (
    NonMathLabelKind,
    infer_non_math_label_reason,
)
from doc_processing.latex_utils.references.normalization import (
    SourceLabelKey,
    normalize_source_label_key,
)

from ..latex_utils.statements.context import (
    extract_line_context,
    line_number_from_pos,
    line_positions,
)
from ..latex_utils.syntax.comments import is_position_commented


@dataclass(frozen=True, slots=True)
class RawLabelOccurrence:
    """One uncommented canonical label occurrence in exact raw coordinates."""

    source_label: SourceLabelKey
    source_file_rel: str
    char_span: tuple[int, int]
    line_number: int
    raw_tex: str
    line_context: Mapping[str, str]
    content_excerpt: str
    non_math_reason: NonMathLabelKind | None


def _scan_file_label_occurrences(
    source_file_rel: str,
    content: str,
    *,
    lines: Sequence[str],
    line_starts: Sequence[int],
    comment_mask: str | None,
) -> list[RawLabelOccurrence]:
    occurrences: list[RawLabelOccurrence] = []
    for match in LABEL_RE.finditer(content):
        if comment_mask is not None:
            if comment_mask[match.start()] != content[match.start()]:
                continue
        elif is_position_commented(content, match.start()):
            continue

        raw_label = match.group(1)
        source_label = normalize_source_label_key(raw_label)
        if source_label is None:
            continue
        window_start = max(0, match.start() - 220)
        window_end = min(len(content), match.end() + 220)
        context = content[window_start:window_end]
        line_number = line_number_from_pos(line_starts, match.start())
        occurrences.append(
            RawLabelOccurrence(
                source_label=source_label,
                source_file_rel=source_file_rel,
                char_span=(match.start(), match.end()),
                line_number=line_number,
                raw_tex=match.group(0),
                line_context=extract_line_context(lines, line_number),
                content_excerpt=context.strip()[:220],
                non_math_reason=infer_non_math_label_reason(source_label, context),
            )
        )
    return occurrences


def collect_raw_label_occurrences(
    tex_contents: Mapping[str, str],
    *,
    source_lines: Mapping[str, Sequence[str]] | None = None,
    source_line_starts: Mapping[str, Sequence[int]] | None = None,
    source_comment_masks: Mapping[str, str] | None = None,
) -> tuple[RawLabelOccurrence, ...]:
    """Discover raw label occurrences once in source/document order."""

    occurrences: list[RawLabelOccurrence] = []
    for source_file_rel, content in tex_contents.items():
        lines = source_lines.get(source_file_rel) if source_lines is not None else None
        line_starts = (
            source_line_starts.get(source_file_rel)
            if source_line_starts is not None
            else None
        )
        if lines is None or line_starts is None:
            lines, line_starts = line_positions(content)
        comment_mask = (
            source_comment_masks.get(source_file_rel)
            if source_comment_masks is not None
            else None
        )
        if comment_mask is not None and len(comment_mask) != len(content):
            raise ValueError("raw label comment mask has the wrong length")
        occurrences.extend(
            _scan_file_label_occurrences(
                source_file_rel,
                content,
                lines=lines,
                line_starts=line_starts,
                comment_mask=comment_mask,
            )
        )
    return tuple(occurrences)


__all__ = ["RawLabelOccurrence", "collect_raw_label_occurrences"]
