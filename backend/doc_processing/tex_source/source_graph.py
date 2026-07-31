"""Deterministic TeX root selection and source-order include traversal."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import hashlib
from pathlib import Path, PurePosixPath
import re

from doc_processing.latex_utils.syntax.text import mask_latex_comments

from .contracts import (
    SourceGraph,
    SourceSegment,
    TexDocumentPosition,
    TexSourceDiagnostic,
)
from .source_file_policy import is_generated_tex_source


_DOCUMENTCLASS_RE = re.compile(r"\\documentclass(?:\[[^\]]*\])?\s*\{", re.I)
_INCLUDE_RE = re.compile(
    r"\\(?P<command>input|include|subfile)(?![A-Za-z@])\*?\s*"
    r"(?:\{\s*(?P<braced>[^{}]+?)\s*\}|(?P<bare>[^\s%{}]+))",
    re.I,
)
_CONVENTIONAL_ROOTS = {
    "main.tex": 35,
    "paper.tex": 32,
    "article.tex": 30,
    "manuscript.tex": 28,
    "submission.tex": 24,
}
_ROOT_PENALTIES = ("template", "sample", "example", "response", "coverletter")
_MAX_SOURCE_FILE_BYTES = 64 * 1024 * 1024
_MAX_DIAGNOSTICS = 100


@dataclass(frozen=True, slots=True)
class _SourceSnapshot:
    relative_path: str
    resolved_path: Path
    text: str
    graph_comment_mask: str
    bibliography_comment_mask: str
    lines: tuple[str, ...]
    line_starts: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _SourceTreeAnalysis:
    graph: SourceGraph
    files: dict[str, _SourceSnapshot]


@dataclass(frozen=True, slots=True)
class _SourceOccurrenceSegments:
    starts: tuple[int, ...]
    segments: tuple[SourceSegment, ...]


@dataclass(frozen=True, slots=True)
class SourceCoordinateIndex:
    """Extraction-local raw-offset index over include-expanded source segments."""

    _by_source: dict[str, tuple[_SourceOccurrenceSegments, ...]]
    _last_segment_by_source: dict[str, SourceSegment]

    @classmethod
    def from_graph(cls, graph: SourceGraph) -> SourceCoordinateIndex:
        grouped: dict[str, dict[int, list[SourceSegment]]] = {}
        last_segment_by_source: dict[str, SourceSegment] = {}
        for segment in graph.source_segments:
            grouped.setdefault(segment.source_file, {}).setdefault(
                segment.source_occurrence, []
            ).append(segment)
            last_segment_by_source[segment.source_file] = segment

        by_source: dict[str, tuple[_SourceOccurrenceSegments, ...]] = {}
        for source_file, by_occurrence in grouped.items():
            occurrences: list[_SourceOccurrenceSegments] = []
            for segments in by_occurrence.values():
                # Traversal appends each occurrence's slices in increasing raw
                # offset and encounters occurrences in document order.
                ordered = tuple(segments)
                occurrences.append(
                    _SourceOccurrenceSegments(
                        starts=tuple(item.char_start for item in ordered),
                        segments=ordered,
                    )
                )
            by_source[source_file] = tuple(occurrences)
        return cls(
            _by_source=by_source,
            _last_segment_by_source=last_segment_by_source,
        )

    def positions_for_raw_offset(
        self, source_file: str, raw_offset: int
    ) -> list[TexDocumentPosition]:
        positioned: list[tuple[int, TexDocumentPosition]] = []
        for occurrence in self._by_source.get(source_file, ()):
            index = bisect_right(occurrence.starts, raw_offset) - 1
            if index < 0:
                continue
            segment = occurrence.segments[index]
            if raw_offset >= segment.char_end:
                continue
            positioned.append(
                (
                    segment.document_order,
                    TexDocumentPosition(
                        segment_order=segment.document_order,
                        char_offset=raw_offset,
                        source_occurrence=segment.source_occurrence,
                    ),
                )
            )
        if positioned:
            return [position for _, position in positioned]

        # Empty/end-of-file fragments have no non-empty containing segment.
        # Retain the historical position adjacent to the source's last segment.
        segment = self._last_segment_by_source.get(source_file)
        if segment is None:
            return []
        return [
            TexDocumentPosition(
                segment_order=segment.document_order,
                char_offset=raw_offset,
                source_occurrence=segment.source_occurrence,
            )
        ]


def _line_starts(text: str) -> tuple[int, ...]:
    return (
        0,
        *(index + 1 for index, character in enumerate(text) if character == "\n"),
    )


def _mask_source_graph_comments(text: str) -> str:
    """Mask graph-selection comments using its historical LF-only semantics."""

    chars = list(text)
    line_start = 0
    while line_start < len(chars):
        line_end = text.find("\n", line_start)
        if line_end < 0:
            line_end = len(chars)
        pos = line_start
        while pos < line_end:
            if chars[pos] == "%":
                slashes = 0
                cursor = pos - 1
                while cursor >= line_start and chars[cursor] == "\\":
                    slashes += 1
                    cursor -= 1
                if slashes % 2 == 0:
                    for index in range(pos, line_end):
                        chars[index] = " "
                    break
            pos += 1
        line_start = line_end + 1
    return "".join(chars)


def _read_tex_files(
    source_root: Path,
) -> tuple[dict[str, _SourceSnapshot], list[TexSourceDiagnostic]]:
    diagnostics: list[TexSourceDiagnostic] = []
    files: dict[str, _SourceSnapshot] = {}
    resolved_root = source_root.resolve()
    for candidate in sorted(
        source_root.rglob("*.tex"), key=lambda path: path.as_posix()
    ):
        relative = candidate.relative_to(source_root).as_posix()
        if is_generated_tex_source(relative):
            diagnostics.append(
                TexSourceDiagnostic(
                    code="generated_source_ignored",
                    message="editor/backup-generated TeX source was ignored",
                    source_file=relative,
                )
            )
            continue
        try:
            if candidate.is_symlink():
                diagnostics.append(
                    TexSourceDiagnostic(
                        code="source_symlink_ignored",
                        message="symbolic-link TeX source was ignored",
                        source_file=relative,
                    )
                )
                continue
            resolved = candidate.resolve()
            if not resolved.is_relative_to(resolved_root) or not candidate.is_file():
                diagnostics.append(
                    TexSourceDiagnostic(
                        code="source_path_outside_root",
                        message="TeX source path resolved outside the source root",
                        severity="error",
                        source_file=relative,
                    )
                )
                continue
            if candidate.stat().st_size > _MAX_SOURCE_FILE_BYTES:
                diagnostics.append(
                    TexSourceDiagnostic(
                        code="source_file_too_large",
                        message="TeX source exceeded the parser file-size limit",
                        severity="error",
                        source_file=relative,
                    )
                )
                continue
            text = candidate.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            diagnostics.append(
                TexSourceDiagnostic(
                    code="source_file_unreadable",
                    message=f"TeX source could not be read: {exc.__class__.__name__}",
                    severity="error",
                    source_file=relative,
                )
            )
            continue
        files[relative] = _SourceSnapshot(
            relative_path=relative,
            resolved_path=resolved,
            text=text,
            graph_comment_mask=_mask_source_graph_comments(text),
            # Bibliography discovery historically uses splitlines semantics,
            # which differ from graph selection for uncommon bare-CR input.
            bibliography_comment_mask=mask_latex_comments(text),
            lines=tuple(text.split("\n")),
            line_starts=_line_starts(text),
        )
    return files, diagnostics


def _readme_hints(
    source_root: Path,
    paths: set[str],
    files: dict[str, _SourceSnapshot],
) -> set[str]:
    hints: set[str] = set()
    for readme in sorted(source_root.glob("00README*")):
        if not readme.is_file() or readme.is_symlink():
            continue
        relative = readme.relative_to(source_root).as_posix()
        snapshot = files.get(relative)
        if snapshot is not None:
            text = snapshot.text
        else:
            if readme.name.endswith(".tex"):
                # A TeX README rejected at source admission cannot re-enter as
                # an unbounded root-ranking hint through this secondary path.
                continue
            try:
                text = readme.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
        lower_text = text.casefold()
        for path in paths:
            if (
                path.casefold() in lower_text
                or Path(path).name.casefold() in lower_text
            ):
                hints.add(path)
    return hints


def _root_score(source: _SourceSnapshot, *, readme_hint: bool) -> tuple[int, int, str]:
    name = Path(source.relative_path).name.casefold()
    score = 0
    if _DOCUMENTCLASS_RE.search(source.graph_comment_mask):
        score += 100
    score += _CONVENTIONAL_ROOTS.get(name, 0)
    if readme_hint:
        score += 45
    if "\\begin{document}" in source.graph_comment_mask:
        score += 15
    if any(token in name for token in _ROOT_PENALTIES):
        score -= 80
    depth = len(PurePosixPath(source.relative_path).parts)
    return score, -depth, source.relative_path


def _resolve_include(
    *,
    current_file: str,
    raw_path: str,
    available: dict[str, _SourceSnapshot],
) -> str | None:
    token = raw_path.strip().strip("\"'")
    if not token or "\\" in token:
        return None
    posix = PurePosixPath(token)
    if posix.is_absolute() or any(part == ".." for part in posix.parts):
        return None
    parent = PurePosixPath(current_file).parent
    candidates = [parent / posix]
    if parent != PurePosixPath("."):
        candidates.append(posix)
    for candidate in candidates:
        variants = [candidate]
        if not candidate.suffix:
            variants.insert(0, candidate.with_suffix(".tex"))
        for variant in variants:
            normalized = variant.as_posix().removeprefix("./")
            if normalized in available:
                return normalized
    return None


def _traverse(
    selected_root: str,
    files: dict[str, _SourceSnapshot],
    diagnostics: list[TexSourceDiagnostic],
) -> tuple[list[str], list[SourceSegment]]:
    ordered: list[str] = []
    visited: set[str] = set()
    active: list[str] = []
    occurrences: dict[str, int] = {}
    segments: list[SourceSegment] = []

    def visit(relative: str) -> None:
        if relative in active:
            diagnostics.append(
                TexSourceDiagnostic(
                    code="include_cycle",
                    message="TeX include cycle was ignored",
                    source_file=relative,
                )
            )
            return
        occurrence = occurrences.get(relative, 0)
        occurrences[relative] = occurrence + 1
        if relative not in visited:
            visited.add(relative)
            ordered.append(relative)
        active.append(relative)
        source = files[relative]
        cursor = 0
        for match in _INCLUDE_RE.finditer(source.graph_comment_mask):
            raw_path = match.group("braced") or match.group("bare") or ""
            resolved = _resolve_include(
                current_file=relative,
                raw_path=raw_path,
                available=files,
            )
            if resolved is None:
                diagnostics.append(
                    TexSourceDiagnostic(
                        code="include_missing_or_unsafe",
                        message=f"included TeX source was missing or unsafe: {raw_path.strip()}",
                        source_file=relative,
                    )
                )
                continue
            if cursor < match.start():
                segments.append(
                    SourceSegment(
                        source_file=relative,
                        char_start=cursor,
                        char_end=match.start(),
                        document_order=len(segments),
                        source_occurrence=occurrence,
                    )
                )
            cursor = match.end()
            visit(resolved)
        if cursor < len(source.text):
            segments.append(
                SourceSegment(
                    source_file=relative,
                    char_start=cursor,
                    char_end=len(source.text),
                    document_order=len(segments),
                    source_occurrence=occurrence,
                )
            )
        active.pop()

    visit(selected_root)
    return ordered, segments


def _source_tree_hash(files: dict[str, _SourceSnapshot], ordered: list[str]) -> str:
    digest = hashlib.sha256()
    for relative in ordered:
        encoded_path = relative.encode("utf-8")
        encoded_text = files[relative].text.encode("utf-8")
        digest.update(len(encoded_path).to_bytes(4, "big"))
        digest.update(encoded_path)
        digest.update(len(encoded_text).to_bytes(8, "big"))
        digest.update(encoded_text)
    return digest.hexdigest()


def _analyze_source_tree(source_root: Path) -> _SourceTreeAnalysis | None:
    """Admit and analyze each TeX source once for one extraction lifecycle.

    When no document root can be identified, the documented fallback chooses
    the highest-ranked lexical file and appends every other readable TeX file in
    lexical order.  This preserves fragment-only submissions without allowing
    unrelated files to contaminate a document with an identifiable root.
    """

    files, diagnostics = _read_tex_files(source_root)
    if not files:
        return None
    hints = _readme_hints(source_root, set(files), files)
    scored = [
        (source, _root_score(source, readme_hint=source.relative_path in hints))
        for source in files.values()
    ]
    ranked = [
        source
        for source, _ in sorted(
            scored,
            key=lambda item: (-item[1][0], -item[1][1], item[1][2]),
        )
    ]
    selected = ranked[0].relative_path
    selected_source = files[selected]
    has_identifiable_root = bool(
        _DOCUMENTCLASS_RE.search(selected_source.graph_comment_mask)
        or Path(selected).name.casefold() in _CONVENTIONAL_ROOTS
        or selected in hints
    )
    ordered, segments = _traverse(selected, files, diagnostics)
    if not has_identifiable_root:
        diagnostics.append(
            TexSourceDiagnostic(
                code="root_fallback",
                message="no document root was identifiable; using deterministic fragment fallback",
                source_file=selected,
            )
        )
        ordered_set = set(ordered)
        remaining = [path for path in sorted(files) if path not in ordered_set]
        for path in remaining:
            ordered.append(path)
            segments.append(
                SourceSegment(
                    source_file=path,
                    char_start=0,
                    char_end=len(files[path].text),
                    document_order=len(segments),
                    source_occurrence=0,
                )
            )
    alternatives = tuple(source.relative_path for source in ranked[1:])
    if len(diagnostics) > _MAX_DIAGNOSTICS:
        omitted = len(diagnostics) - (_MAX_DIAGNOSTICS - 1)
        diagnostics = [
            *diagnostics[: _MAX_DIAGNOSTICS - 1],
            TexSourceDiagnostic(
                code="diagnostics_truncated",
                message=f"{omitted} additional source diagnostics were omitted",
            ),
        ]
    return _SourceTreeAnalysis(
        graph=SourceGraph(
            selected_root=selected,
            reachable_files=tuple(ordered),
            alternative_roots=alternatives,
            source_tree_hash=_source_tree_hash(files, ordered),
            source_segments=tuple(segments),
            diagnostics=tuple(diagnostics),
        ),
        files=files,
    )


def select_source_graph(source_root: Path) -> SourceGraph | None:
    """Select one document root and traverse reachable inputs deterministically."""

    analysis = _analyze_source_tree(source_root)
    return analysis.graph if analysis is not None else None


__all__ = ["SourceCoordinateIndex", "select_source_graph"]
