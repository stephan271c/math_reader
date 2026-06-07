from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from app.chat.context.types import PdfChatContext


@dataclass(frozen=True, slots=True)
class ProjectScope:
    project_id: UUID


def project_scope_from_context(context: PdfChatContext | None) -> ProjectScope:
    if context is None:
        raise ValueError("PDF chat tools require runtime context.")
    return ProjectScope(
        project_id=UUID(context["project_id"]),
    )
