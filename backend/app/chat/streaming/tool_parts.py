from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal, TypeGuard, cast

from langchain_core.messages import ToolMessage
from pydantic import ValidationError

from app.chat.context.message_metadata_types import (
    PersistedDataPart,
    PersistedToolPart,
    PersistedUiPart,
)
from app.chat.agent.tool.types import RetrievalSourceArtifact, ToolArtifact
from app.chat.streaming.langchain_adapter import content_to_text
from app.chat.streaming.protocol import (
    DataRagSourcesChunk,
    DataStatementSearchSourceChunk,
    RagCitationSource,
    RagSourcesData,
    StatementSearchSourceData,
    StatementSearchSourceTarget,
    ToolInputAvailableChunk,
    ToolOutputAvailableChunk,
    ToolOutputErrorChunk,
)
from app.statement_index.types import (
    StatementSearchSourceArtifact,
    StatementSearchSourceTarget as StatementSearchSourceTargetPayload,
)

_TOOL_STEP_TITLES = {
    "retrieve_project_context": "Retrieving context",
    "statement_search": "Using statement search",
    "read_file": "Reading PDF markdown",
    "list_project_documents": "Listing documents",
    "invalid_tool": "Tool error",
}

__all__ = [
    "PersistedUiParts",
    "ToolOutputResult",
    "stream_tool_input_chunk",
    "stream_tool_output_chunk",
    "tool_data_chunks",
    "tool_input_from_args",
    "tool_output_result",
    "tool_step_title",
]


@dataclass(frozen=True, slots=True)
class ToolOutputResult:
    status: Literal["success", "error"]
    output: Any
    error_text: str | None = None
    artifact: ToolArtifact | None = None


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
        output_result: ToolOutputResult,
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

    def add_data_chunk(
        self,
        chunk: DataStatementSearchSourceChunk | DataRagSourcesChunk,
    ) -> None:
        self.parts.append(_persisted_data_part(chunk))


def tool_input_from_args(args: Any) -> dict[str, Any]:
    return args if isinstance(args, dict) else {}


def stream_tool_input_chunk(
    *,
    tool_call_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    title: str,
) -> ToolInputAvailableChunk:
    return ToolInputAvailableChunk(
        toolCallId=tool_call_id,
        toolName=tool_name,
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


def stream_tool_output_chunk(
    tool_call_id: str,
    output_result: ToolOutputResult,
) -> ToolOutputAvailableChunk | ToolOutputErrorChunk:
    if output_result.status == "error":
        return ToolOutputErrorChunk(
            toolCallId=tool_call_id,
            errorText=output_result.error_text or "",
        )
    return ToolOutputAvailableChunk(
        toolCallId=tool_call_id,
        output=output_result.output,
    )


def tool_data_chunks(
    tool_call_id: str,
    output_result: ToolOutputResult,
) -> tuple[DataStatementSearchSourceChunk | DataRagSourcesChunk, ...]:
    chunks: list[DataStatementSearchSourceChunk | DataRagSourcesChunk] = []
    source_chunk = _statement_search_source_chunk(tool_call_id, output_result)
    if source_chunk is not None:
        chunks.append(source_chunk)
    rag_chunk = _rag_sources_chunk(tool_call_id, output_result)
    if rag_chunk is not None:
        chunks.append(rag_chunk)
    return tuple(chunks)


def _statement_search_source_chunk(
    tool_call_id: str,
    output_result: ToolOutputResult,
) -> DataStatementSearchSourceChunk | None:
    artifact = output_result.artifact
    if output_result.status == "error" or artifact is None:
        return None
    if not _is_statement_search_artifact(artifact):
        return None
    data = _statement_search_source_data(tool_call_id, artifact)
    if data is None:
        return None
    return DataStatementSearchSourceChunk(
        id=tool_call_id,
        data=data,
    )


def _rag_sources_chunk(
    tool_call_id: str,
    output_result: ToolOutputResult,
) -> DataRagSourcesChunk | None:
    artifact = output_result.artifact
    if output_result.status == "error" or artifact is None:
        return None
    if not _is_rag_sources_artifact(artifact):
        return None
    return DataRagSourcesChunk(
        id=tool_call_id,
        data=RagSourcesData(
            toolCallId=tool_call_id,
            sources=[
                RagCitationSource.model_validate(source)
                for source in artifact["sources"]
            ],
        ),
    )


def _is_statement_search_artifact(
    artifact: ToolArtifact,
) -> TypeGuard[StatementSearchSourceArtifact]:
    return "sources" not in artifact and isinstance(artifact.get("targets"), list)


def _is_rag_sources_artifact(
    artifact: ToolArtifact,
) -> TypeGuard[RetrievalSourceArtifact]:
    return "targets" not in artifact and isinstance(artifact.get("sources"), list)


def _statement_search_source_data(
    tool_call_id: str,
    artifact: StatementSearchSourceArtifact,
) -> StatementSearchSourceData | None:
    try:
        return StatementSearchSourceData(
            toolCallId=tool_call_id,
            document_id=artifact["document_id"],
            document_title=artifact["document_title"],
            statement_index=artifact["statement_index"],
            name=artifact["name"],
            targets=[
                _statement_search_source_target(target)
                for target in artifact["targets"]
            ],
        )
    except (KeyError, TypeError, ValidationError):
        return None


def _statement_search_source_target(
    target: StatementSearchSourceTargetPayload,
) -> StatementSearchSourceTarget:
    return StatementSearchSourceTarget(
        kind=target["kind"],
        label=target["label"],
        page_indices=target["page_indices"],
        line_regions=target["line_regions"],
        pdf_regions=target["pdf_regions"],
    )


def _persisted_data_part(
    chunk: DataStatementSearchSourceChunk | DataRagSourcesChunk,
) -> PersistedUiPart:
    data = chunk.data.model_dump(by_alias=True)
    part: PersistedDataPart = {
        "type": chunk.type,
        "data": data,
    }
    if chunk.id is not None:
        part["id"] = chunk.id
    return part


def _persisted_tool_output_part(
    output_result: ToolOutputResult,
    matching_part: PersistedUiPart | None,
) -> PersistedUiPart | None:
    if matching_part is None or "toolCallId" not in matching_part:
        return None
    return _updated_persisted_tool_part(output_result, matching_part)


def _updated_persisted_tool_part(
    output_result: ToolOutputResult,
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


def tool_output_result(message: ToolMessage) -> ToolOutputResult:
    output = _parse_tool_output(message.content)
    artifact = _tool_artifact_from_message(message)
    tool_status = getattr(message, "status", "success")
    if tool_status == "error":
        error_text = (
            output if isinstance(output, str) else content_to_text(message.content)
        )
        return ToolOutputResult(
            status="error",
            output=output,
            error_text=error_text,
            artifact=artifact,
        )
    return ToolOutputResult(
        status="success",
        output=output,
        artifact=artifact,
    )


def _tool_artifact_from_message(message: ToolMessage) -> ToolArtifact | None:
    artifact = getattr(message, "artifact", None)
    if not isinstance(artifact, dict):
        return None
    return cast(ToolArtifact, artifact)


def _parse_tool_output(content: object) -> Any:
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content
    return content


def tool_step_title(tool_name: str) -> str:
    return _TOOL_STEP_TITLES.get(tool_name, f"Using {tool_name.replace('_', ' ')}")
