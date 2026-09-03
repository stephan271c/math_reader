"""Normalize model-provided document targeting before tools touch storage.

The public tool contract accepts either project-wide retrieval or an explicit
document. This module only resolves that intent; implementation
modules still enforce project membership before reading document data.
"""

from __future__ import annotations

from app.chat.assistant_payloads import RetrievalTarget
from app.chat.agent.tool.errors import ModelToolInputError


def resolve_retrieval_document_id(
    target: RetrievalTarget,
    document_id: str | None,
) -> str | None:
    """Return the optional document filter implied by the retrieval target."""

    if target == "project":
        return None

    if target == "document":
        if document_id is None:
            raise ModelToolInputError(
                "retrieve_project_context scope='document' requires document_id."
            )
        return document_id

    raise ModelToolInputError(
        "retrieve_project_context scope must be project or document."
    )
