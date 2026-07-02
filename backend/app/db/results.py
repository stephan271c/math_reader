from __future__ import annotations

from typing import Any

from sqlalchemy.engine import CursorResult, Result


def dml_rowcount(result: Result[Any]) -> int:
    """Return a trusted DML rowcount or fail when the driver cannot provide one."""

    if not isinstance(result, CursorResult):
        raise TypeError("DML rowcount requires a SQLAlchemy CursorResult.")
    if not result.supports_sane_rowcount():
        raise RuntimeError("DML rowcount is not supported by the database driver.")

    rowcount = result.rowcount
    if rowcount < 0:
        raise RuntimeError("DML rowcount is unknown.")
    return rowcount
