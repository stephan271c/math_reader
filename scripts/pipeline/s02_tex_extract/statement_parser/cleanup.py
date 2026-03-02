"""Cleanup helpers for extracted statement payloads."""

from __future__ import annotations

from typing import Any


def _strip_internal_statement_fields(statements: list[dict[str, Any]]) -> None:
    for statement in statements:
        for key in list(statement.keys()):
            if key.startswith("_"):
                del statement[key]
