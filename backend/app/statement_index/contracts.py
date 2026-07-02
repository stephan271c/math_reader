"""Shared contract failures for the app-owned statement index."""

from __future__ import annotations


class StatementIndexContractError(ValueError):
    """Raised when statement-index data violates an app boundary invariant."""
