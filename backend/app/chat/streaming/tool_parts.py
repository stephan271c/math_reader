from __future__ import annotations

from copy import deepcopy
import json
from dataclasses import dataclass, field
from typing import Any, Literal, NoReturn, TypeGuard, cast

from langchain_core.messages import ToolMessage
from pydantic import ValidationError

from app.chat.context.message_metadata_types import (
    PersistedDataPart,
    PersistedToolPart,
    PersistedUiPart,
)
from app.chat.agent.tool.types import ToolArtifact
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
from app.region_geometry import RegionGeometryContractError

_TOOL_STEP_TITLES = {
    "retrieve_project_context": "Retrieving context",
    "statement_search": "Using statement search",
    "read_file": "Reading PDF markdown",
    "list_project_documents": "Listing documents",
    "invalid_tool": "Tool error",
}
_STATEMENT_SEARCH_ARTIFACT_KEYS = frozenset(
    (
        "toolCallId",
        "document_id",
        "document_title",
        "statement_index",
        "name",
        "targets",
    )
)
_RAG_SOURCES_ARTIFACT_KEYS = frozenset(("toolCallId", "sources"))
_PERSISTED_TOOL_PART_STATES = frozenset(
    ("input-available", "output-available", "output-error")
)
_STREAM_TOOL_CHUNK_TYPES = frozenset(
    ("tool-input-available", "tool-output-available", "tool-output-error")
)

__all__ = [
    "ChatStreamArtifactContractError",
    "RagSourcesArtifact",
    "StatementSearchSourcesArtifact",
    "ToolStepLedger",
    "ToolOutputResult",
    "required_tool_name",
    "stream_tool_input_chunk",
    "stream_tool_output_chunk",
    "tool_data_chunks",
    "tool_output_result",
    "tool_step_title",
]


class ChatStreamArtifactContractError(RuntimeError):
    """Raised when a successful known tool violates its source artifact contract."""


@dataclass(frozen=True, slots=True)
class StatementSearchSourcesArtifact:
    tool_call_id: str | None
    document_id: str
    document_title: str
    statement_index: int
    name: str
    targets: tuple[StatementSearchSourceTarget, ...]

    @classmethod
    def from_artifact(cls, artifact: Any) -> StatementSearchSourcesArtifact:
        if not isinstance(artifact, dict):
            _raise_artifact_contract(
                "statement_search artifact must be a mapping when output is not null."
            )
        artifact_mapping = cast(dict[str, Any], artifact)
        _validate_artifact_keys(
            tool_name="statement_search",
            artifact=artifact_mapping,
            allowed_keys=_STATEMENT_SEARCH_ARTIFACT_KEYS,
            required_keys=_STATEMENT_SEARCH_ARTIFACT_KEYS,
        )
        artifact_tool_call_id = _validate_artifact_tool_call_id(
            tool_name="statement_search",
            artifact=artifact_mapping,
        )
        if not isinstance(artifact_mapping["targets"], list):
            _raise_artifact_contract(
                "statement_search artifact.targets must be a list."
            )

        try:
            targets = tuple(
                StatementSearchSourceTarget.model_validate(target)
                for target in artifact_mapping["targets"]
            )
            data = StatementSearchSourceData(
                toolCallId="statement_search",
                document_id=artifact_mapping["document_id"],
                document_title=artifact_mapping["document_title"],
                statement_index=artifact_mapping["statement_index"],
                name=artifact_mapping["name"],
                targets=list(targets),
            )
        except (
            KeyError,
            TypeError,
            ValidationError,
            RegionGeometryContractError,
        ) as exc:
            raise ChatStreamArtifactContractError(
                f"statement_search artifact is malformed: {exc}"
            ) from exc

        return cls(
            tool_call_id=artifact_tool_call_id,
            document_id=data.document_id,
            document_title=data.document_title,
            statement_index=data.statement_index,
            name=data.name,
            targets=targets,
        )

    def data_chunk(self, tool_call_id: str) -> DataStatementSearchSourceChunk:
        _validate_matching_artifact_tool_call_id(
            tool_name="statement_search",
            artifact_tool_call_id=self.tool_call_id,
            stream_tool_call_id=tool_call_id,
        )
        return DataStatementSearchSourceChunk(
            id=tool_call_id,
            data=StatementSearchSourceData(
                toolCallId=tool_call_id,
                document_id=self.document_id,
                document_title=self.document_title,
                statement_index=self.statement_index,
                name=self.name,
                targets=list(self.targets),
            ),
        )


@dataclass(frozen=True, slots=True)
class RagSourcesArtifact:
    tool_call_id: str | None
    sources: tuple[RagCitationSource, ...]

    @classmethod
    def from_artifact(cls, artifact: Any) -> RagSourcesArtifact:
        if not isinstance(artifact, dict):
            _raise_artifact_contract(
                "retrieve_project_context artifact must be a mapping."
            )
        artifact_mapping = cast(dict[str, Any], artifact)
        _validate_artifact_keys(
            tool_name="retrieve_project_context",
            artifact=artifact_mapping,
            allowed_keys=_RAG_SOURCES_ARTIFACT_KEYS,
            required_keys=_RAG_SOURCES_ARTIFACT_KEYS,
        )
        artifact_tool_call_id = _validate_artifact_tool_call_id(
            tool_name="retrieve_project_context",
            artifact=artifact_mapping,
        )
        if not isinstance(artifact_mapping["sources"], list):
            _raise_artifact_contract(
                "retrieve_project_context artifact.sources must be a list."
            )

        try:
            sources = tuple(
                RagCitationSource.model_validate(source)
                for source in artifact_mapping["sources"]
            )
        except (
            KeyError,
            TypeError,
            ValidationError,
            RegionGeometryContractError,
        ) as exc:
            raise ChatStreamArtifactContractError(
                f"retrieve_project_context artifact is malformed: {exc}"
            ) from exc
        return cls(tool_call_id=artifact_tool_call_id, sources=sources)

    def data_chunk(self, tool_call_id: str) -> DataRagSourcesChunk:
        _validate_matching_artifact_tool_call_id(
            tool_name="retrieve_project_context",
            artifact_tool_call_id=self.tool_call_id,
            stream_tool_call_id=tool_call_id,
        )
        return DataRagSourcesChunk(
            id=tool_call_id,
            data=RagSourcesData(
                toolCallId=tool_call_id,
                sources=list(self.sources),
            ),
        )


ParsedToolArtifact = StatementSearchSourcesArtifact | RagSourcesArtifact | ToolArtifact


@dataclass(frozen=True, slots=True)
class ToolOutputResult:
    status: Literal["success", "error"]
    output: Any
    tool_name: str
    error_text: str | None = None
    artifact: ParsedToolArtifact | None = None


@dataclass(frozen=True, slots=True)
class _ToolStep:
    tool_name: str
    title: str


@dataclass(slots=True)
class ToolStepLedger:
    _parts: list[PersistedUiPart] = field(default_factory=list, init=False)
    _steps: dict[str, _ToolStep] = field(default_factory=dict, init=False)
    _completed_call_ids: set[str] = field(default_factory=set, init=False)
    _part_indexes_by_call_id: dict[str, int] = field(
        default_factory=dict,
        init=False,
    )

    @property
    def parts(self) -> tuple[PersistedUiPart, ...]:
        return tuple(self.persisted_parts())

    def persisted_parts(self) -> list[PersistedUiPart]:
        return cast(list[PersistedUiPart], deepcopy(self._parts))

    def start_tool_call(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
        tool_input: dict[str, Any],
        title: str,
    ) -> bool:
        if tool_call_id in self._steps:
            return False
        checked_tool_name = required_tool_name(
            tool_name,
            context=f"Tool input for {tool_call_id!r}",
        )
        self._parts.append({"type": "step-start"})
        tool_part_index = len(self._parts)
        self._parts.append(
            _persisted_tool_input_part(
                tool_call_id=tool_call_id,
                tool_name=checked_tool_name,
                tool_input=tool_input,
                title=title,
            )
        )
        self._part_indexes_by_call_id[tool_call_id] = tool_part_index
        self._steps[tool_call_id] = _ToolStep(
            tool_name=checked_tool_name,
            title=title,
        )
        return True

    def is_completed(self, tool_call_id: str) -> bool:
        return tool_call_id in self._completed_call_ids

    def complete_tool_call(
        self,
        tool_call_id: str,
        output_result: ToolOutputResult,
    ) -> bool:
        if tool_call_id in self._completed_call_ids:
            return False
        self._apply_tool_output(tool_call_id, output_result)
        self._completed_call_ids.add(tool_call_id)
        return True

    def add_data_chunk(
        self,
        chunk: DataStatementSearchSourceChunk | DataRagSourcesChunk,
    ) -> None:
        self._parts.append(_persisted_data_part(chunk))

    def finish_uncompleted(self) -> int:
        finished_count = 0
        for tool_call_id in self._steps:
            if tool_call_id in self._completed_call_ids:
                continue
            self._completed_call_ids.add(tool_call_id)
            finished_count += 1
        return finished_count

    def _apply_tool_output(
        self,
        tool_call_id: str,
        output_result: ToolOutputResult,
    ) -> None:
        tool_part_index = self._required_tool_part_index(tool_call_id)
        matching_part = self._parts[tool_part_index]
        checked_tool_name = required_tool_name(
            output_result.tool_name,
            context=f"Tool output for {tool_call_id!r}",
        )
        expected_type = _persisted_tool_part_type(checked_tool_name)
        updated_part = _updated_persisted_tool_part(
            output_result,
            _required_persisted_tool_part(
                tool_call_id=tool_call_id,
                expected_type=expected_type,
                matching_part=matching_part,
            ),
        )
        self._parts[tool_part_index] = updated_part

    def _required_tool_part_index(self, tool_call_id: str) -> int:
        if tool_call_id not in self._part_indexes_by_call_id:
            raise ChatStreamArtifactContractError(
                f"Tool output for {tool_call_id!r} has no registered input part."
            )
        tool_part_index = self._part_indexes_by_call_id[tool_call_id]
        if not 0 <= tool_part_index < len(self._parts):
            raise ChatStreamArtifactContractError(
                f"Tool output for {tool_call_id!r} maps to out-of-range "
                f"ui part index {tool_part_index}."
            )
        return tool_part_index


def required_tool_name(value: object, *, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ChatStreamArtifactContractError(
            f"{context} tool name must be a non-empty string."
        )
    return value


def stream_tool_input_chunk(
    *,
    tool_call_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    title: str,
) -> ToolInputAvailableChunk:
    checked_tool_name = required_tool_name(
        tool_name,
        context=f"Tool input for {tool_call_id!r}",
    )
    return ToolInputAvailableChunk(
        toolCallId=tool_call_id,
        toolName=checked_tool_name,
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
        "type": _persisted_tool_part_type(tool_name),
        "toolCallId": tool_call_id,
        "state": "input-available",
        "input": deepcopy(tool_input),
        "title": title,
    }


def _persisted_tool_part_type(tool_name: str) -> str:
    checked_tool_name = required_tool_name(
        tool_name,
        context="Persisted tool part",
    )
    return f"tool-{checked_tool_name}"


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
    if output_result.status == "error":
        return ()
    if output_result.tool_name == "statement_search":
        return _statement_search_source_chunks(tool_call_id, output_result)
    if output_result.tool_name == "retrieve_project_context":
        return (_required_rag_sources_artifact(output_result).data_chunk(tool_call_id),)
    return ()


def _statement_search_source_chunks(
    tool_call_id: str,
    output_result: ToolOutputResult,
) -> tuple[DataStatementSearchSourceChunk, ...]:
    artifact = output_result.artifact
    if artifact is None and output_result.output is None:
        return ()
    return (
        _required_statement_search_sources_artifact(output_result).data_chunk(
            tool_call_id
        ),
    )


def _required_statement_search_sources_artifact(
    output_result: ToolOutputResult,
) -> StatementSearchSourcesArtifact:
    artifact = output_result.artifact
    if isinstance(artifact, StatementSearchSourcesArtifact):
        return artifact
    _raise_artifact_contract(
        "Successful statement_search output with non-null output requires a "
        "parsed statement-search source artifact."
    )


def _required_rag_sources_artifact(
    output_result: ToolOutputResult,
) -> RagSourcesArtifact:
    artifact = output_result.artifact
    if isinstance(artifact, RagSourcesArtifact):
        return artifact
    _raise_artifact_contract(
        "Successful retrieve_project_context output requires a parsed RAG "
        "sources artifact."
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


def _required_persisted_tool_part(
    *,
    tool_call_id: str,
    expected_type: str,
    matching_part: PersistedUiPart,
) -> PersistedToolPart:
    if not _is_persisted_tool_part(matching_part):
        observed_type = matching_part.get("type")
        raise ChatStreamArtifactContractError(
            f"Tool output for {tool_call_id!r} maps to ui part with type "
            f"{observed_type!r}, not a persisted tool part."
        )
    if matching_part["toolCallId"] != tool_call_id:
        raise ChatStreamArtifactContractError(
            f"Tool output for {tool_call_id!r} maps to ui part for "
            f"{matching_part['toolCallId']!r}."
        )
    observed_type = matching_part["type"]
    if observed_type != expected_type:
        raise ChatStreamArtifactContractError(
            f"Tool output for {tool_call_id!r} expected persisted ui part type "
            f"{expected_type!r}, but observed {observed_type!r}."
        )
    return matching_part


def _is_persisted_tool_part(
    part: PersistedUiPart,
) -> TypeGuard[PersistedToolPart]:
    part_type = part.get("type")
    return (
        isinstance(part_type, str)
        and part_type.startswith("tool-")
        and len(part_type) > len("tool-")
        and part_type not in _STREAM_TOOL_CHUNK_TYPES
        and isinstance(part.get("toolCallId"), str)
        and part.get("state") in _PERSISTED_TOOL_PART_STATES
        and isinstance(part.get("input"), dict)
        and isinstance(part.get("title"), str)
    )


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
        updated_part["output"] = deepcopy(output_result.output)
    return cast(PersistedToolPart, updated_part)


def tool_output_result(message: ToolMessage) -> ToolOutputResult:
    output = _parse_tool_output(message.content)
    tool_name = required_tool_name(
        getattr(message, "name", None),
        context=f"Tool message for {str(message.tool_call_id)!r}",
    )
    artifact = _tool_artifact_from_message(message)
    tool_status = getattr(message, "status", "success")
    if tool_status == "error":
        error_text = (
            output if isinstance(output, str) else content_to_text(message.content)
        )
        return ToolOutputResult(
            status="error",
            output=output,
            tool_name=tool_name,
            error_text=error_text,
            artifact=artifact,
        )
    artifact = _validated_success_tool_artifact(
        tool_name=tool_name,
        output=output,
        artifact=getattr(message, "artifact", None),
    )
    return ToolOutputResult(
        status="success",
        output=output,
        tool_name=tool_name,
        artifact=artifact,
    )


def _tool_artifact_from_message(message: ToolMessage) -> ToolArtifact | None:
    artifact = getattr(message, "artifact", None)
    if not isinstance(artifact, dict):
        return None
    return cast(ToolArtifact, artifact)


def _validated_success_tool_artifact(
    *,
    tool_name: str,
    output: Any,
    artifact: Any,
) -> ParsedToolArtifact | None:
    if tool_name == "statement_search":
        return _validated_statement_search_artifact(output=output, artifact=artifact)
    if tool_name == "retrieve_project_context":
        return _validated_rag_sources_artifact(artifact)
    if not isinstance(artifact, dict):
        return None
    return cast(ToolArtifact, artifact)


def _validated_statement_search_artifact(
    *,
    output: Any,
    artifact: Any,
) -> StatementSearchSourcesArtifact | None:
    if artifact is None and output is None:
        return None
    if output is None:
        _raise_artifact_contract(
            "statement_search artifact must be null when output is null."
        )
    return StatementSearchSourcesArtifact.from_artifact(artifact)


def _validated_rag_sources_artifact(artifact: Any) -> RagSourcesArtifact:
    return RagSourcesArtifact.from_artifact(artifact)


def _validate_artifact_keys(
    *,
    tool_name: str,
    artifact: dict[str, Any],
    allowed_keys: frozenset[str],
    required_keys: frozenset[str],
) -> None:
    extra_keys = sorted(set(artifact) - allowed_keys)
    if extra_keys:
        _raise_artifact_contract(
            f"{tool_name} artifact has unexpected fields: {', '.join(extra_keys)}."
        )
    missing_keys = sorted(required_keys - set(artifact))
    if missing_keys:
        _raise_artifact_contract(
            f"{tool_name} artifact is missing required fields: "
            f"{', '.join(missing_keys)}."
        )


def _validate_artifact_tool_call_id(
    *,
    tool_name: str,
    artifact: dict[str, Any],
) -> str | None:
    tool_call_id = artifact["toolCallId"]
    if tool_call_id is not None and not isinstance(tool_call_id, str):
        _raise_artifact_contract(
            f"{tool_name} artifact.toolCallId must be a string or null."
        )
    return tool_call_id


def _validate_matching_artifact_tool_call_id(
    *,
    tool_name: str,
    artifact_tool_call_id: str | None,
    stream_tool_call_id: str,
) -> None:
    if artifact_tool_call_id is None or artifact_tool_call_id == stream_tool_call_id:
        return
    _raise_artifact_contract(
        f"{tool_name} artifact.toolCallId {artifact_tool_call_id!r} does not match "
        f"stream tool call id {stream_tool_call_id!r}."
    )


def _raise_artifact_contract(message: str) -> NoReturn:
    raise ChatStreamArtifactContractError(message)


def _parse_tool_output(content: object) -> Any:
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content
    return content


def tool_step_title(tool_name: str) -> str:
    return _TOOL_STEP_TITLES.get(tool_name, f"Using {tool_name.replace('_', ' ')}")
