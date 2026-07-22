"""Deterministic TeX root selection and source-order include traversal."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path, PurePosixPath
import re

from .contracts import SourceGraph, SourceSegment, TexSourceDiagnostic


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
class _SourceFile:
    relative_path: str
    text: str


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


def _source_tree_hash(files: dict[str, _SourceFile], ordered: list[str]) -> str:
    digest = hashlib.sha256()
    for relative in ordered:
        encoded_path = relative.encode("utf-8")
        encoded_text = files[relative].text.encode("utf-8")
        digest.update(len(encoded_path).to_bytes(4, "big"))
        digest.update(encoded_path)
        digest.update(len(encoded_text).to_bytes(8, "big"))
        digest.update(encoded_text)
    return digest.hexdigest()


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
    has_identifiable_root = bool(
        _DOCUMENTCLASS_RE.search(_mask_comments(files[selected].text))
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
    if len(diagnostics) > _MAX_DIAGNOSTICS:
        omitted = len(diagnostics) - (_MAX_DIAGNOSTICS - 1)
        diagnostics = [
            *diagnostics[: _MAX_DIAGNOSTICS - 1],
            TexSourceDiagnostic(
                code="diagnostics_truncated",
                message=f"{omitted} additional source diagnostics were omitted",
            ),
        ]
    return SourceGraph(
        selected_root=selected,
        reachable_files=tuple(ordered),
        alternative_roots=alternatives,
        source_tree_hash=_source_tree_hash(files, ordered),
        source_segments=tuple(segments),
        diagnostics=tuple(diagnostics),
    )


__all__ = ["select_source_graph"]
