from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal, cast
from uuid import UUID

from langchain_core.messages import ToolMessage

from app.chat.context.message_metadata_types import (
    ChatMessageMetadata,
    PersistedToolPart,
    PersistedUiPart,
)
from app.chat.enums import ChatMessageRole
from app.chat.streaming.langchain_adapter import _content_to_text
from app.chat.runs.replacement import ChatReplacementPlan, apply_replacement_plan
from app.chat.repository import ChatRepository
from app.chat.streaming.protocol import (
    DataRagSourcesChunk,
    DataStatementSearchSourceChunk,
    ToolInputAvailableChunk,
    ToolOutputAvailableChunk,
    ToolOutputErrorChunk,
)
from app.db.session import get_session_factory

_TOOL_STEP_TITLES = {
    "retrieve_project_context": "Retrieving context",
    "statement_search": "Using statement search",
    "read_file": "Reading PDF markdown",
    "list_project_documents": "Listing documents",
    "invalid_tool": "Tool error",
}

__all__ = [
    "PersistedUiParts",
    "citation_context_from_chat_context",
    "persist_assistant_message",
    "stream_message_metadata",
]


@dataclass(frozen=True, slots=True)
class _ToolOutputResult:
    status: Literal["success", "error"]
    output: Any
    error_text: str | None = None
    artifact: Any = None


@dataclass(slots=True)
class PersistedUiParts:
    parts: list[PersistedUiPart] = field(default_factory=list)
    tool_part_indexes: dict[str, int] = field(default_factory=dict)

    def add_tool_input(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
        tool_input: dict[str, Any],
        title: str,
    ) -> None:
        self.parts.append({"type": "step-start"})
        tool_part_index = len(self.parts)
        self.parts.append(
            _persisted_tool_input_part(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                tool_input=tool_input,
                title=title,
            )
        )
        self.tool_part_indexes[tool_call_id] = tool_part_index

    def apply_tool_output(
        self,
        tool_call_id: str,
        output_result: _ToolOutputResult,
    ) -> None:
        tool_part_index = self.tool_part_indexes.get(tool_call_id)
        matching_part = (
            self.parts[tool_part_index]
            if tool_part_index is not None and 0 <= tool_part_index < len(self.parts)
            else None
        )
        updated_part = _persisted_tool_output_part(output_result, matching_part)
        if tool_part_index is not None and updated_part is not None:
            self.parts[tool_part_index] = updated_part


def _tool_input_from_args(args: Any) -> dict[str, Any]:
    return args if isinstance(args, dict) else {}


def _stream_tool_input_chunk(
    *,
    tool_call_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    title: str,
) -> ToolInputAvailableChunk:
    return ToolInputAvailableChunk(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        input=tool_input,
        title=title,
    )


def _persisted_tool_input_part(
    *,
    tool_call_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    title: str,
) -> PersistedToolPart:
    return {
        "type": f"tool-{tool_name}",
        "toolCallId": tool_call_id,
        "state": "input-available",
        "input": tool_input,
        "title": title,
    }


def _stream_tool_output_chunk(
    tool_call_id: str,
    output_result: _ToolOutputResult,
) -> ToolOutputAvailableChunk | ToolOutputErrorChunk:
    if output_result.status == "error":
        return ToolOutputErrorChunk(
            tool_call_id=tool_call_id,
            error_text=output_result.error_text or "",
        )
    return ToolOutputAvailableChunk(
        tool_call_id=tool_call_id,
        output=output_result.output,
    )


def _statement_search_source_chunk(
    tool_call_id: str,
    output_result: _ToolOutputResult,
) -> DataStatementSearchSourceChunk | None:
    if output_result.status == "error" or not isinstance(output_result.artifact, dict):
        return None
    if "targets" not in output_result.artifact:
        return None
    data = dict(output_result.artifact)
    data["toolCallId"] = tool_call_id
    return DataStatementSearchSourceChunk(
        id=tool_call_id,
        data=data,
    )


def _rag_sources_chunk(
    tool_call_id: str,
    output_result: _ToolOutputResult,
) -> DataRagSourcesChunk | None:
    if output_result.status == "error" or not isinstance(output_result.artifact, dict):
        return None
    sources = output_result.artifact.get("sources")
    if not isinstance(sources, list):
        return None
    data = dict(output_result.artifact)
    data["toolCallId"] = tool_call_id
    return DataRagSourcesChunk(
        id=tool_call_id,
        data=data,
    )


def _persisted_data_part(
    chunk: DataStatementSearchSourceChunk | DataRagSourcesChunk,
) -> PersistedUiPart:
    return {
        "type": chunk.type,
        **({"id": chunk.id} if chunk.id is not None else {}),
        "data": chunk.data.model_dump(by_alias=True)
        if hasattr(chunk.data, "model_dump")
        else chunk.data,
    }


def _persisted_tool_output_part(
    output_result: _ToolOutputResult,
    matching_part: PersistedUiPart | None,
) -> PersistedUiPart | None:
    if matching_part is None or "toolCallId" not in matching_part:
        return None
    return _updated_persisted_tool_part(output_result, matching_part)


def _updated_persisted_tool_part(
    output_result: _ToolOutputResult,
    matching_part: PersistedToolPart,
) -> PersistedToolPart:
    if output_result.status == "error":
        updated_part = {
            key: value for key, value in matching_part.items() if key != "output"
        }
        updated_part["state"] = "output-error"
        updated_part["errorText"] = output_result.error_text or ""
    else:
        updated_part = {
            key: value for key, value in matching_part.items() if key != "errorText"
        }
        updated_part["state"] = "output-available"
        updated_part["output"] = output_result.output
    return cast(PersistedToolPart, updated_part)


def _tool_output_result(message: ToolMessage) -> _ToolOutputResult:
    output = _parse_tool_output(message.content)
    tool_status = getattr(message, "status", "success")
    if tool_status == "error":
        error_text = (
            output if isinstance(output, str) else _content_to_text(message.content)
        )
        return _ToolOutputResult(
            status="error",
            output=output,
            error_text=error_text,
            artifact=getattr(message, "artifact", None),
        )
    return _ToolOutputResult(
        status="success",
        output=output,
        artifact=getattr(message, "artifact", None),
    )


def _parse_tool_output(content: object) -> Any:
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content
    return content


def _tool_step_title(tool_name: str) -> str:
    return _TOOL_STEP_TITLES.get(tool_name, f"Using {tool_name.replace('_', ' ')}")


async def persist_assistant_message(
    *,
    thread_id: UUID,
    assistant_message_id: UUID,
    turn_id: UUID,
    emitted_text: str,
    persisted_ui_parts: list[PersistedUiPart],
    citation_context: dict[str, str | None] | None = None,
    replacement_plan: ChatReplacementPlan | None = None,
) -> None:
    session_factory = get_session_factory()
    async with session_factory() as session:
        repository = ChatRepository(session)
        await apply_replacement_plan(
            repository=repository,
            thread_id=thread_id,
            replacement_plan=replacement_plan,
        )
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content=emitted_text,
            message_id=assistant_message_id,
            metadata_json=_assistant_metadata(
                emitted_text=emitted_text,
                persisted_ui_parts=persisted_ui_parts,
                citation_context=citation_context,
            ),
            turn_id=turn_id,
        )
        await session.commit()


def _assistant_metadata(
    *,
    emitted_text: str,
    persisted_ui_parts: list[PersistedUiPart],
    citation_context: dict[str, str | None] | None = None,
) -> ChatMessageMetadata | None:
    metadata: ChatMessageMetadata = {}
    if persisted_ui_parts:
        metadata["ui_parts"] = persisted_ui_parts
    if citation_context is not None:
        metadata["citation_context"] = citation_context
    if not emitted_text:
        metadata["empty_response"] = True
    return metadata or None


def citation_context_from_chat_context(
    context: dict[str, Any],
) -> dict[str, str | None] | None:
    document_id = context.get("currentPdfDocumentId")
    if not isinstance(document_id, str) or not document_id.strip():
        return None
    return {"current_pdf_document_id": document_id.strip()}


def stream_message_metadata(
    *,
    assistant_message_id: UUID,
    citation_context: dict[str, str | None] | None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {"backend_message_id": str(assistant_message_id)}
    if citation_context is not None:
        metadata["citation_context"] = citation_context
    return metadata
