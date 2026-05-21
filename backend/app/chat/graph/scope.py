from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from langchain_core.runnables import RunnableConfig


@dataclass(slots=True)
class ChatScope:
    project_id: UUID


def extract_scope(config: RunnableConfig | None) -> ChatScope:
    configurable = (config or {}).get("configurable") or {}
    project_id = configurable.get("project_id")
    if not project_id:
        raise ValueError("Chat runs require configurable.project_id.")

    return ChatScope(
        project_id=UUID(str(project_id)),
    )


def scope_metadata(project_id: str) -> dict[str, object]:
    return {
        "project_id": project_id,
    }
