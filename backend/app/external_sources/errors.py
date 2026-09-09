"""Application-owned external-source failure taxonomy.

These exception types separate model-recoverable boundary failures from corrupted
persisted state and violated application contracts.  Dependency-specific errors
must be translated to ``ExternalSourceUnavailableError`` at the retrieval boundary,
not exposed through chat tool content.
"""

from __future__ import annotations


class ExternalSourceError(Exception):
    """Base class for classified external-source application failures."""


class ExternalSourceInputError(ExternalSourceError, ValueError):
    """Raised for invalid external-source references or read parameters."""


class ExternalSourceNotFoundError(ExternalSourceError, LookupError):
    """Raised when an exact admitted reference is missing or stale."""


class ExternalSourceUnavailableError(ExternalSourceError, RuntimeError):
    """Raised when an external-source dependency is temporarily unavailable."""


class ExternalSourceInvariantError(ExternalSourceError, RuntimeError):
    """Raised for corrupted projections or violated internal source invariants."""


__all__ = [
    "ExternalSourceError",
    "ExternalSourceInputError",
    "ExternalSourceInvariantError",
    "ExternalSourceNotFoundError",
    "ExternalSourceUnavailableError",
]
