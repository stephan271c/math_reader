"""Conservative admission policy for TeX source candidates."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path, PurePath, PurePosixPath
import re


DOCUMENT_ROOT_RE = re.compile(r"\\documentclass(?:\[[^\]]*\])?\s*\{", re.I)


@dataclass(frozen=True, slots=True)
class TexBuildDirectives:
    """Declarative arXiv build settings; these never execute project scripts."""

    roots: tuple[str, ...] = ()
    ignored: frozenset[str] = frozenset()
    compiler: str | None = None


def read_build_directives(source_root: Path) -> TexBuildDirectives:
    path = source_root / "00README.json"
    if not path.exists():
        return TexBuildDirectives()
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 256 * 1024:
        raise ValueError("arXiv build metadata is not a bounded regular file")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("arXiv build metadata must be an object")
    process = data.get("process", {})
    sources = data.get("sources", [])
    if not isinstance(process, dict) or not isinstance(sources, list):
        raise ValueError("arXiv build metadata has invalid process or sources")
    compiler = process.get("compiler")
    if isinstance(compiler, dict):
        # Structured equivalents from the arXiv 00README specification.
        compiler = {
            ("etex", "latex", "pdf"): "pdflatex",
            ("etex", "latex", "dvi"): "latex",
            ("xetex", "latex", "pdf"): "xelatex",
            ("luatex", "latex", "pdf"): "lualatex",
        }.get(
            (
                str(compiler.get("engine")),
                str(compiler.get("lang")),
                str(compiler.get("output")),
            ),
            "unsupported",
        )
    if compiler is not None and not isinstance(compiler, str):
        raise ValueError("arXiv compiler must be a string or compiler specification")
    roots: list[str] = []
    ignored: set[str] = set()
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("arXiv source entry must be an object")
        filename = source.get("filename")
        if not isinstance(filename, str):
            raise ValueError("arXiv source entry must name a file")
        relative = PurePosixPath(filename)
        if (
            not filename
            or relative.is_absolute()
            or ".." in relative.parts
            or relative.as_posix() != filename
            or "\\" in filename
            or "\x00" in filename
        ):
            raise ValueError("arXiv source entry must be a canonical relative path")
        usage = source.get("usage", "toplevel")
        if usage == "toplevel":
            if filename not in roots:
                roots.append(filename)
        elif usage == "ignore":
            ignored.add(filename)
        elif usage != "include":
            raise ValueError("arXiv source usage is unsupported")
    if ignored.intersection(roots):
        raise ValueError("arXiv source cannot be both ignored and a document root")
    return TexBuildDirectives(tuple(roots), frozenset(ignored), compiler)


def source_root_score(
    path: str | PurePath, comment_mask: str, *, readme_hint: bool = False
) -> int:
    """Use the same root evidence for static extraction and compilation."""

    return (
        (10 if DOCUMENT_ROOT_RE.search(comment_mask) else 0)
        + root_filename_score(path)
        + (45 if readme_hint else 0)
        + (15 if "\\begin{document}" in comment_mask else 0)
    )


_EDITOR_TEMP_NAMES = {"__latexindent_temp.tex"}
_BACKUP_SUFFIXES = ("-backup.tex",)
_CONVENTIONAL_ROOT_SCORES = {
    "main.tex": 35,
    "paper.tex": 32,
    "article.tex": 30,
    "manuscript.tex": 28,
    "submission.tex": 24,
}
_NON_MANUSCRIPT_ROOT_TOKENS = (
    "template",
    "sample",
    "example",
    "response",
    "coverletter",
)


def has_editor_artifact_name(path: str | PurePath) -> bool:
    """Return whether *path* has a recognized editor temporary or backup name.

    The policy intentionally recognizes only unambiguous filenames.  More
    general names such as ``draft.tex`` or ``old.tex`` may be legitimate roots
    in historical arXiv submissions and therefore remain eligible.
    """

    name = PurePath(path).name.casefold()
    return name in _EDITOR_TEMP_NAMES or name.endswith(_BACKUP_SUFFIXES)


def root_filename_score(path: str | PurePath) -> int:
    """Return the shared general filename contribution to root ranking."""

    name = PurePath(path).name.casefold()
    score = _CONVENTIONAL_ROOT_SCORES.get(name, 0)
    if any(token in name for token in _NON_MANUSCRIPT_ROOT_TOKENS):
        score -= 80
    return score


__all__ = ["has_editor_artifact_name", "root_filename_score"]
