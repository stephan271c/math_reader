"""Conservative admission policy for TeX source candidates."""

from __future__ import annotations

from pathlib import PurePath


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
