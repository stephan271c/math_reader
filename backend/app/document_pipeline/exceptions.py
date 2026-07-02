"""Document pipeline exception types shared across dispatch and task lifecycle."""

from __future__ import annotations


class DocumentPipelineDispatchError(RuntimeError):
    """Raised when the task broker rejects or cannot accept dispatch."""
