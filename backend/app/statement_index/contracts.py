"""Shared contract failures for the app-owned statement index."""

from __future__ import annotations


class StatementIndexContractError(ValueError):
    """Raised when statement-index data violates an app boundary invariant."""


class StatementIndexStorageInvariantError(RuntimeError):
    """Raised when a canonical stored statement row cannot be hydrated."""


class StatementIndexAlignmentAdmissionError(StatementIndexContractError):
    """Accepted statement spans cannot be served by current durable alignment."""
