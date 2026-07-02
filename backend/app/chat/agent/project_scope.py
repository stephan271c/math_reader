"""Project scoping helpers for chat agent context."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from app.chat.context.types import PdfChatContext


@dataclass(frozen=True, slots=True)
class ProjectScope:
    """Validated project boundary used by agent tools and prompt context."""

    project_id: UUID


def project_scope_from_context(context: PdfChatContext) -> ProjectScope:
    """Validate context project_id before tools treat it as scope."""
    return ProjectScope(
        project_id=UUID(context["project_id"]),
    )
