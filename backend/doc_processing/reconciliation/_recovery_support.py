"""Pure helpers shared by generic and reference-backed recovery."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import PurePosixPath
import re

from doc_processing.tex_source.contracts import TexStatement

from ._state import _TexRow


def _template_source(statement: TexStatement) -> bool:
    suspicious = {"template", "sample", "example", "skeleton"}
    path = PurePosixPath(statement.span.source_file)
    tokens = {
        token
        for part in path.parts
        for token in re.split(r"[^a-z0-9]+", PurePosixPath(part).stem.casefold())
        if token
    }
    return bool(tokens & suspicious)


def _monotone_statement_bounds(
    tex_rows: Sequence[_TexRow], position: int, document_length: int
) -> tuple[int, int, bool]:
    previous = next(
        (
            row.canonical_location.span
            for row in reversed(tex_rows[:position])
            if row.canonical_location is not None
        ),
        None,
    )
    following = next(
        (
            row.canonical_location.span
            for row in tex_rows[position + 1 :]
            if row.canonical_location is not None
        ),
        None,
    )
    start = previous.end if previous is not None else 0
    end = following.start if following is not None else document_length
    if start > end:
        return 0, document_length, False
    return start, end, previous is not None or following is not None
