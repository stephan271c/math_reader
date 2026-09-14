"""Deterministic TeX root selection and source-order include traversal."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
import hashlib
from pathlib import Path, PurePosixPath
import re
from typing import Literal

from doc_processing.latex_utils.syntax.text import mask_latex_comments

from .contracts import (
    SourceGraph,
    SourceSegment,
    TexCompilationArtifacts,
    TexDocumentPosition,
    TexSourceDiagnostic,
)
from .latex_utils.syntax.groups import balanced_group_span, skip_whitespace
from .latex_utils.syntax.conditionals import scan_conditionals
from .latex_utils.syntax.comments import CommentIndex
from .latex_utils.syntax.definitions import collect_latex_definition_spans
from .latex_utils.syntax.math_spans import collect_latex_protected_spans
from .latex_utils.syntax.spans import is_position_in_spans, merge_spans
from .source_file_policy import (
    has_editor_artifact_name,
    root_filename_score,
    read_build_directives,
    source_root_score,
)


_DOCUMENTCLASS_RE = re.compile(r"\\documentclass(?:\[[^\]]*\])?\s*\{", re.I)
_DEPENDENCY_COMMAND_RE = re.compile(r"\\(?P<command>[A-Za-z@]+)")
_LITERAL_DEPENDENCY_COMMANDS = {
    "documentclass",
    "include",
    "input",
    "requirepackage",
    "subfile",
    "import",
    "subimport",
    "usepackage",
}
_UNSUPPORTED_DEPENDENCY_COMMANDS = {
    "externaldocument",
    "iffileexists",
    "includeonly",
    "inputiffileexists",
}
_ROOT_SOURCE_SUFFIXES = frozenset({".tex", ".ltx"})
_STRUCTURAL_SOURCE_SUFFIXES = frozenset({".tex", ".ltx", ".sty", ".cls"})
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


@dataclass(frozen=True, slots=True)
class _SourceTreeAnalysis:
    graph: SourceGraph
    files: dict[str, _SourceSnapshot]


@dataclass(frozen=True, slots=True)
class _SourceOccurrenceSegments:
    starts: tuple[int, ...]
    segments: tuple[SourceSegment, ...]


@dataclass(frozen=True, slots=True)
class _DependencyOccurrence:
    command: str
    start: int
    end: int
    raw_paths: tuple[str, ...]
    kind: Literal["source", "package", "class"]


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


def _admit_source_file(
    source_root: Path,
    relative: str,
    *,
    files: dict[str, _SourceSnapshot],
    diagnostics: list[TexSourceDiagnostic],
    diagnosed_paths: set[tuple[str, str]],
    compiler_confirmed: bool = False,
) -> _SourceSnapshot | None:
    """Read one named archive-local source without widening source discovery."""

    existing = files.get(relative)
    if existing is not None:
        return existing
    candidate = source_root / relative
    resolved_root = source_root.resolve()

    def diagnose(
        code: str,
        message: str,
        *,
        severity: Literal["warning", "error"] = "warning",
    ) -> None:
        identity = (code, relative)
        if identity in diagnosed_paths:
            return
        diagnosed_paths.add(identity)
        diagnostics.append(
            TexSourceDiagnostic(
                code=code,
                message=message,
                severity=severity,
                source_file=relative,
            )
        )

    if has_editor_artifact_name(relative) and not compiler_confirmed:
        diagnose(
            "generated_source_ignored",
            "editor/backup-generated TeX source was ignored",
        )
        return None
    try:
        if candidate.is_symlink():
            diagnose(
                "source_symlink_ignored",
                "symbolic-link TeX source was ignored",
            )
            return None
        resolved = candidate.resolve()
        if not resolved.is_relative_to(resolved_root) or not candidate.is_file():
            diagnose(
                "source_path_outside_root",
                "TeX source path resolved outside the source root",
                severity="error",
            )
            return None
        if candidate.stat().st_size > _MAX_SOURCE_FILE_BYTES:
            diagnose(
                "source_file_too_large",
                "TeX source exceeded the parser file-size limit",
                severity="error",
            )
            return None
        text = candidate.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        diagnose(
            "source_file_unreadable",
            f"TeX source could not be read: {exc.__class__.__name__}",
            severity="error",
        )
        return None

    snapshot = _SourceSnapshot(
        relative_path=relative,
        resolved_path=resolved,
        text=text,
        graph_comment_mask=_mask_source_graph_comments(text),
        # Bibliography discovery historically uses splitlines semantics,
        # which differ from graph selection for uncommon bare-CR input.
        bibliography_comment_mask=mask_latex_comments(text),
        lines=tuple(text.split("\n")),
    )
    files[relative] = snapshot
    return snapshot


def _read_source_files(
    source_root: Path,
) -> tuple[
    dict[str, _SourceSnapshot],
    list[TexSourceDiagnostic],
    set[tuple[str, str]],
]:
    diagnostics: list[TexSourceDiagnostic] = []
    files: dict[str, _SourceSnapshot] = {}
    diagnosed_paths: set[tuple[str, str]] = set()
    candidates = sorted(
        (
            path
            for path in source_root.rglob("*")
            if path.suffix.casefold() in _STRUCTURAL_SOURCE_SUFFIXES
        ),
        key=lambda path: path.as_posix(),
    )
    for candidate in candidates:
        relative = candidate.relative_to(source_root).as_posix()
        _admit_source_file(
            source_root,
            relative,
            files=files,
            diagnostics=diagnostics,
            diagnosed_paths=diagnosed_paths,
        )
    return files, diagnostics, diagnosed_paths


def _readme_hints(
    source_root: Path,
    paths: set[str],
    files: dict[str, _SourceSnapshot],
) -> set[str]:
    hints: set[str] = set()
    for readme in sorted(source_root.glob("00README*")):
        if readme.name == "00README.json":
            continue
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
    score = source_root_score(
        source.relative_path, source.graph_comment_mask, readme_hint=readme_hint
    )
    depth = len(PurePosixPath(source.relative_path).parts)
    return score, -depth, source.relative_path


def _group_argument(
    text: str, pos: int, opener: str, closer: str
) -> tuple[int, str] | None:
    start = skip_whitespace(text, pos)
    span = balanced_group_span(text, start, opener, closer)
    if span is None:
        return None
    _, end = span
    return end, text[start + 1 : end - 1]


def _dependency_occurrences(
    source: _SourceSnapshot,
    diagnostics: list[TexSourceDiagnostic],
) -> list[_DependencyOccurrence]:
    """Read the bounded literal dependency subset from a comment-masked file."""

    text = source.graph_comment_mask
    occurrences: list[_DependencyOccurrence] = []
    comment_index = CommentIndex.from_text(source.text)
    ignored_spans = merge_spans(
        collect_latex_definition_spans(
            source.text,
            is_commented=comment_index.contains,
        )
        + collect_latex_protected_spans(
            source.text,
            is_commented=comment_index.contains,
        )
    )
    skip_until = 0
    for match in _DEPENDENCY_COMMAND_RE.finditer(text):
        if match.start() < skip_until or is_position_in_spans(
            ignored_spans, match.start()
        ):
            continue
        command = match.group("command").casefold()
        if command in _UNSUPPORTED_DEPENDENCY_COMMANDS:
            diagnostics.append(
                TexSourceDiagnostic(
                    code="dependency_command_unsupported",
                    message=f"dependency command {command} is outside the literal source subset",
                    source_file=source.relative_path,
                )
            )
            pos = match.end()
            for _ in range(4):
                optional = _group_argument(text, pos, "[", "]")
                if optional is not None:
                    pos = optional[0]
                    continue
                required = _group_argument(text, pos, "{", "}")
                if required is None:
                    break
                pos = required[0]
            skip_until = max(skip_until, pos)
            continue
        if command not in _LITERAL_DEPENDENCY_COMMANDS:
            continue

        pos = skip_whitespace(text, match.end())
        if pos < len(text) and text[pos] == "*":
            pos = skip_whitespace(text, pos + 1)

        if command in {"documentclass", "usepackage", "requirepackage"}:
            optional = _group_argument(text, pos, "[", "]")
            if optional is not None:
                pos = optional[0]
            packages = _group_argument(text, pos, "{", "}")
            if packages is None:
                diagnostics.append(
                    TexSourceDiagnostic(
                        code="dependency_syntax_unsupported",
                        message=f"dependency command {command} has no literal package group",
                        source_file=source.relative_path,
                    )
                )
                continue
            end, package_text = packages
            paths = tuple(
                item.strip() for item in package_text.split(",") if item.strip()
            )
            if not paths:
                diagnostics.append(
                    TexSourceDiagnostic(
                        code="dependency_syntax_unsupported",
                        message=f"dependency command {command} has an empty package group",
                        source_file=source.relative_path,
                    )
                )
                continue
            occurrences.append(
                _DependencyOccurrence(
                    command,
                    match.start(),
                    end,
                    paths,
                    "class" if command == "documentclass" else "package",
                )
            )
            continue

        if command in {"import", "subimport"}:
            directory = _group_argument(text, pos, "{", "}")
            if directory is None:
                diagnostics.append(
                    TexSourceDiagnostic(
                        code="dependency_syntax_unsupported",
                        message=f"dependency command {command} has no literal directory group",
                        source_file=source.relative_path,
                    )
                )
                continue
            pos, directory_text = directory
            dependency = _group_argument(text, pos, "{", "}")
            if dependency is None:
                diagnostics.append(
                    TexSourceDiagnostic(
                        code="dependency_syntax_unsupported",
                        message=f"dependency command {command} has no literal file group",
                        source_file=source.relative_path,
                    )
                )
                continue
            end, dependency_text = dependency
            raw_path = str(
                PurePosixPath(directory_text.strip()) / dependency_text.strip()
            )
            occurrences.append(
                _DependencyOccurrence(
                    command,
                    match.start(),
                    end,
                    (raw_path,),
                    "source",
                )
            )
            continue

        dependency = _group_argument(text, pos, "{", "}")
        if dependency is not None:
            end, raw_path = dependency
        else:
            bare_start = skip_whitespace(text, pos)
            end = bare_start
            while (
                end < len(text) and not text[end].isspace() and text[end] not in "%{}"
            ):
                end += 1
            raw_path = text[bare_start:end]
        if not raw_path.strip():
            diagnostics.append(
                TexSourceDiagnostic(
                    code="dependency_syntax_unsupported",
                    message=f"dependency command {command} has no literal path",
                    source_file=source.relative_path,
                )
            )
            continue
        occurrences.append(
            _DependencyOccurrence(
                command,
                match.start(),
                end,
                (raw_path,),
                "source",
            )
        )
    return occurrences


def _literal_path(
    raw_path: str,
) -> tuple[PurePosixPath | None, Literal["literal", "dynamic", "unsafe"]]:
    token = raw_path.strip().strip("\"'")
    if not token or any(character in token for character in "\\#$~{}"):
        return None, "dynamic"
    posix = PurePosixPath(token)
    if (
        posix.is_absolute()
        or not posix.parts
        or any(part in {"", ".", ".."} for part in posix.parts)
    ):
        return None, "unsafe"
    return posix, "literal"


def _resolve_dependency(
    *,
    source_root: Path,
    current_file: str,
    raw_path: str,
    kind: Literal["source", "package", "class"],
    available: dict[str, _SourceSnapshot],
    diagnostics: list[TexSourceDiagnostic],
    diagnosed_paths: set[tuple[str, str]],
) -> tuple[str | None, Literal["literal", "dynamic", "unsafe", "missing"]]:
    posix, status = _literal_path(raw_path)
    if posix is None:
        return None, status
    parent = PurePosixPath(current_file).parent
    candidates = [parent / posix]
    if parent != PurePosixPath("."):
        candidates.append(posix)
    for candidate in candidates:
        variants = [candidate]
        if not candidate.suffix:
            variants = (
                [candidate.with_suffix(".sty"), candidate]
                if kind == "package"
                else [candidate.with_suffix(".cls"), candidate]
                if kind == "class"
                else [
                    candidate.with_suffix(".tex"),
                    candidate.with_suffix(".ltx"),
                    candidate,
                ]
            )
        for variant in variants:
            normalized = variant.as_posix().removeprefix("./")
            snapshot = available.get(normalized)
            if snapshot is None and not variant.suffix:
                named_candidate = source_root / normalized
                if named_candidate.exists() or named_candidate.is_symlink():
                    snapshot = _admit_source_file(
                        source_root,
                        normalized,
                        files=available,
                        diagnostics=diagnostics,
                        diagnosed_paths=diagnosed_paths,
                    )
            if snapshot is not None:
                return normalized, "literal"
    return None, "missing"


def _traverse(
    selected_root: str,
    source_root: Path,
    files: dict[str, _SourceSnapshot],
    diagnostics: list[TexSourceDiagnostic],
    diagnosed_paths: set[tuple[str, str]],
    compiler_occurrences: tuple[str, ...] | None = None,
) -> tuple[list[str], list[SourceSegment], list[str]]:
    ordered: list[str] = []
    visited: set[str] = set()
    active: list[str] = []
    occurrences: dict[str, int] = {}
    occurrence_order: list[str] = []
    segments: list[SourceSegment] = []
    permitted_counts = Counter(compiler_occurrences or ())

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
        occurrence_order.append(relative)
        if relative not in visited:
            visited.add(relative)
            ordered.append(relative)
        active.append(relative)
        source = files[relative]
        conditional_scan = scan_conditionals(source.text)
        if conditional_scan.uncertain_spans:
            diagnostics.append(
                TexSourceDiagnostic(
                    code="dependency_conditional_uncertain",
                    message="dynamic TeX conditional left dependency reachability uncertain",
                    source_file=relative,
                )
            )
        cursor = 0
        for dependency in _dependency_occurrences(source, diagnostics):
            proven_inactive = is_position_in_spans(
                conditional_scan.inactive_spans, dependency.start
            )
            resolved_paths: list[str] = []
            for raw_path in dependency.raw_paths:
                resolved, status = _resolve_dependency(
                    source_root=source_root,
                    current_file=relative,
                    raw_path=raw_path,
                    kind=dependency.kind,
                    available=files,
                    diagnostics=diagnostics,
                    diagnosed_paths=diagnosed_paths,
                )
                if resolved is None:
                    if proven_inactive:
                        continue
                    if dependency.kind == "class" and status == "missing":
                        continue
                    diagnostics.append(
                        TexSourceDiagnostic(
                            code=(
                                "dependency_dynamic_path"
                                if status == "dynamic"
                                else "dependency_unsafe_path"
                                if status == "unsafe"
                                else "package_dependency_external"
                                if dependency.kind == "package"
                                else "dependency_missing"
                            ),
                            message=(
                                f"dependency command {dependency.command} used a dynamic path"
                                if status == "dynamic"
                                else f"dependency command {dependency.command} used an unsafe path"
                                if status == "unsafe"
                                else f"package dependency {raw_path} was not bundled in the archive"
                                if dependency.kind == "package"
                                else f"dependency command {dependency.command} did not resolve inside the archive"
                            ),
                            source_file=relative,
                        )
                    )
                    continue
                if compiler_occurrences is not None and (
                    occurrences.get(resolved, 0) >= permitted_counts[resolved]
                ):
                    continue
                resolved_paths.append(resolved)
            if proven_inactive and not resolved_paths:
                diagnostics.append(
                    TexSourceDiagnostic(
                        code="dependency_conditional_path",
                        message="dependency command occurs in a branch proven inactive",
                        source_file=relative,
                    )
                )
                continue
            if proven_inactive and compiler_occurrences is None:
                diagnostics.append(
                    TexSourceDiagnostic(
                        code="dependency_conditional_path",
                        message="dependency command occurs in a branch proven inactive",
                        source_file=relative,
                    )
                )
                continue
            if proven_inactive:
                diagnostics.append(
                    TexSourceDiagnostic(
                        code="compiler_overrode_inactive_dependency",
                        message="compiler-confirmed input overrode static inactive-branch evidence",
                        source_file=relative,
                    )
                )
            if not resolved_paths:
                continue
            if cursor < dependency.start:
                segments.append(
                    SourceSegment(
                        source_file=relative,
                        char_start=cursor,
                        char_end=dependency.start,
                        document_order=len(segments),
                        source_occurrence=occurrence,
                    )
                )
            cursor = dependency.end
            for resolved in resolved_paths:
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
    return ordered, segments, occurrence_order


def reconcile_recorder_input_runs(
    source_root: Path,
    selected_root: str,
    input_runs: tuple[str, ...],
) -> tuple[str, ...]:
    """Recover literal execution multiplicity from lossless recorder access runs.

    TeX recorder files contain lookup/open access rows rather than a portable
    one-row-per-execution stream. Consecutive same-file accesses therefore form
    one lossless run. When the existing literal traversal has the same run
    sequence, its occurrence multiplicity is the bounded representable order;
    otherwise the access runs remain unchanged and graph reconciliation later
    withholds exact positions.
    """

    files: dict[str, _SourceSnapshot] = {}
    diagnostics: list[TexSourceDiagnostic] = []
    diagnosed_paths: set[tuple[str, str]] = set()
    for relative in dict.fromkeys(input_runs):
        _admit_source_file(
            source_root,
            relative,
            files=files,
            diagnostics=diagnostics,
            diagnosed_paths=diagnosed_paths,
            compiler_confirmed=True,
        )
    if selected_root not in files:
        return input_runs
    _, _, literal_occurrences = _traverse(
        selected_root,
        source_root,
        files,
        diagnostics,
        diagnosed_paths,
    )
    literal_runs = tuple(
        relative
        for index, relative in enumerate(literal_occurrences)
        if index == 0 or literal_occurrences[index - 1] != relative
    )
    return tuple(literal_occurrences) if literal_runs == input_runs else input_runs


def _source_tree_hash(
    files: dict[str, _SourceSnapshot],
    selected_root: str,
    occurrence_order: list[str] | tuple[str, ...],
) -> str:
    digest = hashlib.sha256()
    digest.update(selected_root.encode("utf-8"))
    for relative in occurrence_order:
        encoded_path = relative.encode("utf-8")
        encoded_text = files[relative].text.encode("utf-8")
        digest.update(len(encoded_path).to_bytes(4, "big"))
        digest.update(encoded_path)
        digest.update(len(encoded_text).to_bytes(8, "big"))
        digest.update(encoded_text)
    return digest.hexdigest()


def _analyze_source_tree(
    source_root: Path,
    compilation: TexCompilationArtifacts | None = None,
) -> _SourceTreeAnalysis | None:
    """Admit and analyze each TeX source once for one extraction lifecycle.

    When no document root can be identified, the documented fallback chooses
    the highest-ranked lexical file and appends every other readable TeX file in
    lexical order.  This preserves fragment-only submissions without allowing
    unrelated files to contaminate a document with an identifiable root.
    """

    traced_occurrences = compilation.traced_inputs if compilation is not None else ()
    if traced_occurrences:
        files: dict[str, _SourceSnapshot] = {}
        diagnostics: list[TexSourceDiagnostic] = []
        diagnosed_paths: set[tuple[str, str]] = set()
    else:
        files, diagnostics, diagnosed_paths = _read_source_files(source_root)
    for relative in dict.fromkeys(traced_occurrences):
        _admit_source_file(
            source_root,
            relative,
            files=files,
            diagnostics=diagnostics,
            diagnosed_paths=diagnosed_paths,
            compiler_confirmed=True,
        )
    root_files = {
        relative: source
        for relative, source in files.items()
        if PurePosixPath(relative).suffix.casefold() in _ROOT_SOURCE_SUFFIXES
    }
    if not root_files:
        return None
    try:
        directives = read_build_directives(source_root)
    except (OSError, ValueError):
        directives = None
    if directives is not None and not traced_occurrences:
        root_files = {
            path: source
            for path, source in root_files.items()
            if path not in directives.ignored
        }
        if not root_files:
            return None
    hints = (
        set(directives.roots).intersection(root_files)
        if directives is not None and directives.roots
        else _readme_hints(source_root, set(root_files), files)
    )
    scored = [
        (source, _root_score(source, readme_hint=source.relative_path in hints))
        for source in root_files.values()
    ]
    ranked = [
        source
        for source, _ in sorted(
            scored,
            key=lambda item: (-item[1][0], -item[1][1], item[1][2]),
        )
    ]
    if traced_occurrences:
        assert compilation is not None and compilation.traced_root is not None
        selected = compilation.traced_root
    elif (
        directives is not None
        and directives.roots
        and directives.roots[0] in root_files
    ):
        selected = directives.roots[0]
    else:
        selected = ranked[0].relative_path
    if selected not in files:
        return None
    selected_source = files[selected]
    explicit_document_roots = tuple(
        source.relative_path
        for source in ranked
        if _DOCUMENTCLASS_RE.search(source.graph_comment_mask)
    )
    hinted_explicit_roots = tuple(
        path for path in explicit_document_roots if path in hints
    )
    if (
        not traced_occurrences
        and len(explicit_document_roots) > 1
        and len(hinted_explicit_roots) != 1
    ):
        diagnostics.append(
            TexSourceDiagnostic(
                code="ambiguous_document_root",
                message="multiple complete TeX document roots were found without one decisive README hint",
                source_file=selected,
            )
        )
    has_identifiable_root = bool(
        _DOCUMENTCLASS_RE.search(selected_source.graph_comment_mask)
        or root_filename_score(selected) > 0
        or selected in hints
    )
    ordered, segments, occurrence_order = _traverse(
        selected,
        source_root,
        files,
        diagnostics,
        diagnosed_paths,
        compiler_occurrences=traced_occurrences or None,
    )
    trace_positions_representable = bool(
        traced_occurrences and tuple(occurrence_order) == traced_occurrences
    )
    if traced_occurrences:
        reachable = list(dict.fromkeys(traced_occurrences))
        missing_from_graph = [path for path in reachable if path not in files]
        if missing_from_graph:
            diagnostics.append(
                TexSourceDiagnostic(
                    code="compiler_trace_graph_omission",
                    message="compiler trace named a source that structural admission omitted",
                    severity="error",
                )
            )
        if not trace_positions_representable:
            diagnostics.append(
                TexSourceDiagnostic(
                    code="compiler_order_unrepresentable",
                    message="literal include offsets could not represent recorder occurrence order",
                )
            )
            # The trace still defines reachable files, but a sequence that cannot
            # be reconciled with literal include offsets has no exact expanded-
            # document coordinates. Preserve the semantic files and facts while
            # deliberately withholding positions.
            segments = []
        ordered = [path for path in reachable if path in files]
        occurrence_order = [path for path in traced_occurrences if path in files]
    elif not has_identifiable_root:
        diagnostics.append(
            TexSourceDiagnostic(
                code="root_fallback",
                message="no document root was identifiable; using deterministic fragment fallback",
                source_file=selected,
            )
        )
        ordered_set = set(ordered)
        remaining = [path for path in sorted(root_files) if path not in ordered_set]
        for path in remaining:
            ordered.append(path)
            occurrence_order.append(path)
            segments.append(
                SourceSegment(
                    source_file=path,
                    char_start=0,
                    char_end=len(files[path].text),
                    document_order=len(segments),
                    source_occurrence=0,
                )
            )
    alternatives = tuple(
        source.relative_path for source in ranked if source.relative_path != selected
    )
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
            source_tree_hash=_source_tree_hash(files, selected, occurrence_order),
            source_segments=tuple(segments),
            source_occurrences=tuple(occurrence_order),
            diagnostics=tuple(diagnostics),
        ),
        files=files,
    )


def select_source_graph(
    source_root: Path,
    *,
    compilation: TexCompilationArtifacts | None = None,
) -> SourceGraph | None:
    """Select one document root and traverse reachable inputs deterministically."""

    analysis = _analyze_source_tree(source_root, compilation)
    return analysis.graph if analysis is not None else None


__all__ = ["SourceCoordinateIndex", "select_source_graph"]
