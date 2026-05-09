from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from langchain_core.runnables import RunnableConfig


@dataclass(slots=True)
class ChatScope:
    project_id: UUID
    document_ids: list[UUID]


def extract_scope(config: RunnableConfig | None) -> ChatScope:
    configurable = (config or {}).get("configurable") or {}
    project_id = configurable.get("project_id")
    if not project_id:
        raise ValueError("Chat runs require configurable.project_id.")

    document_ids = configurable.get("document_ids") or []
    return ChatScope(
        project_id=UUID(str(project_id)),
        document_ids=[UUID(str(document_id)) for document_id in document_ids],
    )


def scope_metadata(project_id: str, document_ids: Sequence[str]) -> dict[str, object]:
    return {
        "project_id": project_id,
        "document_ids": list(document_ids),
    }
