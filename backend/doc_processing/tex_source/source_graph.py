"""Deterministic TeX root selection and source-order include traversal."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
from pathlib import Path, PurePosixPath
import re
import stat

from .contracts import AuxRootCandidate, SourceGraph, SourceSegment, TexSourceDiagnostic


_DOCUMENTCLASS_RE = re.compile(r"\\documentclass(?:\[[^\]]*\])?\s*\{", re.I)
_INCLUDE_RE = re.compile(
    r"\\(?P<command>input|include|subfile)\*?\s*(?:\{\s*(?P<braced>[^{}]+?)\s*\}|(?P<bare>[^\s%{}]+))",
    re.I,
)
_LOCAL_DEPENDENCY_RE = re.compile(
    r"\\(?P<command>documentclass|loadclass|usepackage|requirepackage|"
    r"bibliography|bibliographystyle|"
    r"addbibresource|includegraphics|input|include)\*?\s*"
    r"(?:\[[^\]]*\]\s*)?\{(?P<paths>[^{}]+)\}",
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
_MAX_LOCAL_DEPENDENCY_FILES = 256
_MAX_LOCAL_DEPENDENCY_BYTES = 128 * 1024 * 1024
_MAX_LOCAL_DEPENDENCY_DEPTH = 24
_MAX_LOCAL_DEPENDENCY_PATH_LENGTH = 512
_MAX_LOCAL_DEPENDENCY_STAT_CHECKS = _MAX_LOCAL_DEPENDENCY_FILES * 2
_TEXT_LOCAL_SUFFIXES = frozenset({".cls", ".sty", ".bbl"})
_LOCAL_INPUT_SUFFIXES = frozenset(
    {
        ".cls",
        ".sty",
        ".bib",
        ".bbl",
        ".bst",
        ".def",
        ".cfg",
        ".png",
        ".jpg",
        ".jpeg",
        ".pdf",
        ".eps",
        ".svg",
    }
)
_COMMAND_SUFFIXES = {
    "documentclass": (".cls",),
    "loadclass": (".cls",),
    "usepackage": (".sty",),
    "requirepackage": (".sty",),
    "bibliography": (".bib",),
    "bibliographystyle": (".bst",),
    "addbibresource": (".bib",),
    "includegraphics": (".pdf", ".png", ".jpg", ".jpeg", ".eps", ".svg"),
}


@dataclass(frozen=True, slots=True)
class _SourceFile:
    relative_path: str
    text: str


@dataclass(slots=True)
class _LocalDependencyBudget:
    resolution_requests: int = 0
    stat_checks: int = 0
    accepted_files: int = 0
    accepted_bytes: int = 0

    def begin_resolution(self) -> None:
        if self.resolution_requests >= _MAX_LOCAL_DEPENDENCY_FILES:
            raise ValueError("candidate local dependency reference limit exceeded")
        self.resolution_requests += 1

    def begin_stat(self) -> None:
        if self.stat_checks >= _MAX_LOCAL_DEPENDENCY_STAT_CHECKS:
            raise ValueError("candidate local dependency stat limit exceeded")
        self.stat_checks += 1

    def accept_file(self, size: int) -> None:
        next_file_count = self.accepted_files + 1
        next_total_bytes = self.accepted_bytes + size
        if (
            next_file_count > _MAX_LOCAL_DEPENDENCY_FILES
            or size > _MAX_SOURCE_FILE_BYTES
            or next_total_bytes > _MAX_LOCAL_DEPENDENCY_BYTES
        ):
            raise ValueError("candidate local dependencies exceed compiler bounds")
        self.accepted_files = next_file_count
        self.accepted_bytes = next_total_bytes


def _mask_comments(text: str) -> str:
    """Mask TeX comments while preserving offsets and newlines."""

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
) -> tuple[dict[str, _SourceFile], list[TexSourceDiagnostic]]:
    diagnostics: list[TexSourceDiagnostic] = []
    files: dict[str, _SourceFile] = {}
    resolved_root = source_root.resolve()
    for candidate in sorted(
        source_root.rglob("*.tex"), key=lambda path: path.as_posix()
    ):
        relative = candidate.relative_to(source_root).as_posix()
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
        files[relative] = _SourceFile(relative_path=relative, text=text)
    return files, diagnostics


def _readme_hints(source_root: Path, paths: set[str]) -> set[str]:
    hints: set[str] = set()
    for readme in sorted(source_root.glob("00README*")):
        if not readme.is_file() or readme.is_symlink():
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


def _root_score(source: _SourceFile, *, readme_hint: bool) -> tuple[int, int, str]:
    masked = _mask_comments(source.text)
    name = Path(source.relative_path).name.casefold()
    score = 0
    if _DOCUMENTCLASS_RE.search(masked):
        score += 100
    score += _CONVENTIONAL_ROOTS.get(name, 0)
    if readme_hint:
        score += 45
    if "\\begin{document}" in masked:
        score += 15
    if any(token in name for token in _ROOT_PENALTIES):
        score -= 80
    depth = len(PurePosixPath(source.relative_path).parts)
    return score, -depth, source.relative_path


def _is_identifiable_root(source: _SourceFile, *, readme_hint: bool) -> bool:
    masked = _mask_comments(source.text)
    name = Path(source.relative_path).name.casefold()
    if any(token in name for token in _ROOT_PENALTIES) and not readme_hint:
        return False
    return bool(
        _DOCUMENTCLASS_RE.search(masked) or name in _CONVENTIONAL_ROOTS or readme_hint
    )


def _resolve_include(
    *,
    current_file: str,
    raw_path: str,
    available: dict[str, _SourceFile],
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
    files: dict[str, _SourceFile],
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
        masked = _mask_comments(source.text)
        cursor = 0
        for match in _INCLUDE_RE.finditer(masked):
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


def _source_tree_hash(source_root: Path, ordered: list[str]) -> str:
    digest = hashlib.sha256()
    for relative in ordered:
        encoded_path = relative.encode("utf-8")
        payload = (source_root / relative).read_bytes()
        digest.update(len(encoded_path).to_bytes(4, "big"))
        digest.update(encoded_path)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _dependency_variants(command: str, raw_path: str) -> tuple[PurePosixPath, ...]:
    token = raw_path.strip().strip("\"'")
    if not token or "\\" in token:
        return ()
    path = PurePosixPath(token)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        return ()
    suffix = path.suffix.casefold()
    if suffix:
        return (path,) if suffix in _LOCAL_INPUT_SUFFIXES else ()
    return tuple(
        path.with_suffix(suffix) for suffix in _COMMAND_SUFFIXES.get(command, ())
    )


def _resolve_local_dependency(
    source_root: Path,
    *,
    current_file: str,
    variant: PurePosixPath,
    budget: _LocalDependencyBudget,
) -> tuple[str, int] | None:
    parent = PurePosixPath(current_file).parent
    candidates = [parent / variant]
    if parent != PurePosixPath("."):
        candidates.append(variant)
    resolved_root = source_root.resolve()
    for candidate in candidates:
        relative = candidate.as_posix().removeprefix("./")
        if (
            len(relative) > _MAX_LOCAL_DEPENDENCY_PATH_LENGTH
            or len(PurePosixPath(relative).parts) > _MAX_LOCAL_DEPENDENCY_DEPTH
        ):
            continue
        path = source_root / relative
        try:
            budget.begin_stat()
            file_stat = path.lstat()
            if stat.S_ISLNK(file_stat.st_mode) or not stat.S_ISREG(file_stat.st_mode):
                continue
            resolved = path.resolve()
        except OSError:
            continue
        if resolved.is_relative_to(resolved_root):
            return relative, file_stat.st_size
    return None


def _candidate_with_local_dependencies(
    source_root: Path,
    candidate: AuxRootCandidate,
) -> AuxRootCandidate:
    """Add only bounded, referenced, candidate-local non-TeX dependencies."""

    ordered = list(candidate.reachable_files)
    discovered = set(ordered)
    queued_resolution_requests: set[tuple[str, str]] = set()
    queue = deque(candidate.reachable_files)
    budget = _LocalDependencyBudget()

    def discover_dependency(
        *,
        current_file: str,
        variants: tuple[PurePosixPath, ...],
    ) -> None:
        for variant in variants:
            request = (current_file, variant.as_posix())
            if request in queued_resolution_requests:
                continue
            budget.begin_resolution()
            queued_resolution_requests.add(request)
            resolved = _resolve_local_dependency(
                source_root,
                current_file=current_file,
                variant=variant,
                budget=budget,
            )
            if resolved is None:
                continue
            dependency, size = resolved
            if dependency not in discovered:
                # Account for the complete file before allowing either the
                # ordered closure or processing worklist to grow.
                budget.accept_file(size)
                discovered.add(dependency)
                ordered.append(dependency)
                queue.append(dependency)
            return

    root_bbl = PurePosixPath(candidate.root).with_suffix(".bbl")
    discover_dependency(
        current_file=candidate.root,
        variants=(PurePosixPath(root_bbl.name),),
    )

    while queue:
        relative = queue.popleft()
        path = source_root / relative
        if path.suffix.casefold() not in {".tex", *_TEXT_LOCAL_SUFFIXES}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for match in _LOCAL_DEPENDENCY_RE.finditer(_mask_comments(text)):
            command = match.group("command").casefold()
            for raw_path in match.group("paths").split(","):
                discover_dependency(
                    current_file=relative,
                    variants=_dependency_variants(command, raw_path),
                )
    return AuxRootCandidate(candidate.root, tuple(ordered))


def select_source_graph(source_root: Path) -> SourceGraph | None:
    """Select one document root and traverse reachable inputs deterministically.

    When no document root can be identified, the documented fallback chooses
    the highest-ranked lexical file and appends every other readable TeX file in
    lexical order.  This preserves fragment-only submissions without allowing
    unrelated files to contaminate a document with an identifiable root.
    """

    files, diagnostics = _read_tex_files(source_root)
    if not files:
        return None
    hints = _readme_hints(source_root, set(files))
    ranked = sorted(
        files.values(),
        key=lambda source: (
            -_root_score(source, readme_hint=source.relative_path in hints)[0],
            -_root_score(source, readme_hint=source.relative_path in hints)[1],
            _root_score(source, readme_hint=source.relative_path in hints)[2],
        ),
    )
    selected = ranked[0].relative_path
    has_identifiable_root = _is_identifiable_root(
        files[selected],
        readme_hint=selected in hints,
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
        remaining = [path for path in sorted(files) if path not in set(ordered)]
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
    candidates = [AuxRootCandidate(selected, tuple(ordered))]
    if has_identifiable_root:
        for source in ranked[1:]:
            if not _is_identifiable_root(
                source,
                readme_hint=source.relative_path in hints,
            ):
                continue
            closure, _ = _traverse(source.relative_path, files, [])
            candidates.append(AuxRootCandidate(source.relative_path, tuple(closure)))
    bounded_candidates_list: list[AuxRootCandidate] = []
    for candidate in candidates:
        try:
            bounded_candidates_list.append(
                _candidate_with_local_dependencies(source_root, candidate)
            )
        except (OSError, ValueError) as exc:
            # AUX is optional enrichment. An excessive or unreadable ancillary
            # closure must not discard the independently bounded structural graph.
            diagnostics.append(
                TexSourceDiagnostic(
                    code="aux_local_dependency_limit",
                    message=(
                        "local AUX dependencies were omitted after a bounded "
                        f"scan failure: {exc.__class__.__name__}"
                    ),
                    source_file=candidate.root,
                )
            )
            bounded_candidates_list.append(candidate)
    bounded_candidates = tuple(bounded_candidates_list)
    compilation_paths = sorted(
        {
            relative
            for candidate in bounded_candidates
            for relative in candidate.reachable_files
        }
    )
    return SourceGraph(
        selected_root=selected,
        reachable_files=tuple(ordered),
        alternative_roots=alternatives,
        source_tree_hash=_source_tree_hash(source_root, compilation_paths),
        aux_root_candidates=bounded_candidates,
        source_segments=tuple(segments),
        diagnostics=tuple(diagnostics),
    )


__all__ = ["select_source_graph"]
