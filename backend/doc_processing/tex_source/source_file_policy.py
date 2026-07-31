"""Conservative admission policy for TeX source candidates."""

from __future__ import annotations

from pathlib import PurePath


_EDITOR_TEMP_NAMES = {"__latexindent_temp.tex"}
_BACKUP_SUFFIXES = ("-backup.tex",)


def is_generated_tex_source(path: str | PurePath) -> bool:
    """Return whether *path* is a clearly generated editor/backup source.

    The policy intentionally recognizes only unambiguous filenames.  More
    general names such as ``draft.tex`` or ``old.tex`` may be legitimate roots
    in historical arXiv submissions and therefore remain eligible.
    """

    name = PurePath(path).name.casefold()
    return name in _EDITOR_TEMP_NAMES or name.endswith(_BACKUP_SUFFIXES)


__all__ = ["is_generated_tex_source"]
