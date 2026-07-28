"""Tool streaming and persistence contracts for chat assistant responses.

Known tool artifacts are validated here before they become source data chunks
or persisted UI parts. Unknown tools still stream their raw output, but do not
create structured source events unless a contract is defined in this module.
"""

from __future__ import annotations

from copy import deepcopy
import json
from dataclasses import dataclass, field
from typing import Any, Literal, NoReturn, cast

from langchain_core.messages import ToolMessage
from pydantic import TypeAdapter, ValidationError

from app.chat.assistant_payloads import (
    AssistantDocumentMarkdownRead,
    AssistantHistoricalRetrievalStatementContext,
    AssistantProjectDocumentSummary,
    AssistantRagSourcesPayload,
    AssistantRagSourcesData,
    AssistantRetrievalResult,
    AssistantStatementSearchSourceData,
    AssistantStatementSearchSourcePayload,
    AssistantStatementSearchResult,
    AssistantToolInput,
    AssistantToolOutput,
)
from app.chat.agent.tool.types import ToolArtifact
from app.chat.streaming.langchain_adapter import content_to_text
from app.chat.streaming.protocol import (
    DataRagSourcesChunk,
    DataStatementSearchSourceChunk,
    ToolInputAvailableChunk,
    ToolOutputAvailableChunk,
    ToolOutputErrorChunk,
)
from app.documents.regions import RegionGeometryContractError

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
        "statement_type",
        "author_label",
        "system_number",
        "identifiers",
        "aliases",
        "targets",
    )
)
_STATEMENT_SEARCH_REQUIRED_ARTIFACT_KEYS = frozenset(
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
_KNOWN_TOOL_NAMES = frozenset(
    {
        "list_project_documents",
        "retrieve_project_context",
        "read_file",
        "statement_search",
    }
)
_PROJECT_DOCUMENT_OUTPUT: TypeAdapter[tuple[AssistantProjectDocumentSummary, ...]] = (
    TypeAdapter(tuple[AssistantProjectDocumentSummary, ...])
)
_RETRIEVAL_OUTPUT: TypeAdapter[tuple[AssistantRetrievalResult, ...]] = TypeAdapter(
    tuple[AssistantRetrievalResult, ...]
)
_READ_FILE_OUTPUT: TypeAdapter[AssistantDocumentMarkdownRead] = TypeAdapter(
    AssistantDocumentMarkdownRead
)
_STATEMENT_OUTPUT: TypeAdapter[AssistantStatementSearchResult | None] = TypeAdapter(
    AssistantStatementSearchResult | None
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
    """One admitted source value whose artifact ID may still be null."""

    tool_call_id: str | None
    data: AssistantStatementSearchSourcePayload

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
            required_keys=_STATEMENT_SEARCH_REQUIRED_ARTIFACT_KEYS,
        )
        artifact_tool_call_id = _validate_artifact_tool_call_id(
            tool_name="statement_search",
            artifact=artifact_mapping,
        )
        if not isinstance(artifact_mapping["targets"], list):
            _raise_artifact_contract(
                "statement_search artifact.targets must be a list."
            )

        normalized = {
            key: value for key, value in artifact_mapping.items() if key != "toolCallId"
        }
        for name in ("statement_type", "author_label", "system_number"):
            normalized.setdefault(name, None)
        normalized.setdefault("identifiers", [])
        normalized.setdefault("aliases", [])
        try:
            data = AssistantStatementSearchSourcePayload.model_validate(normalized)
        except (
            KeyError,
            TypeError,
            ValidationError,
            RegionGeometryContractError,
        ) as exc:
            raise ChatStreamArtifactContractError(
                f"statement_search artifact is malformed: {exc}"
            ) from exc

        return cls(tool_call_id=artifact_tool_call_id, data=data)

    def data_chunk(self, tool_call_id: str) -> DataStatementSearchSourceChunk:
        values = {**self.data.__dict__, "tool_call_id": tool_call_id}
        data = AssistantStatementSearchSourceData.model_construct(
            _fields_set=set(self.data.model_fields_set) | {"tool_call_id"},
            **values,
        )
        return DataStatementSearchSourceChunk(
            id=tool_call_id,
            data=data,
        )


@dataclass(frozen=True, slots=True)
class RagSourcesArtifact:
    """One admitted RAG source value whose artifact ID may still be null."""

    tool_call_id: str | None
    data: AssistantRagSourcesPayload

    @classmethod
    def from_artifact(
        cls,
        artifact: Any,
        *,
        tool_name: str,
    ) -> RagSourcesArtifact:
        if not isinstance(artifact, dict):
            _raise_artifact_contract(f"{tool_name} artifact must be a mapping.")
        artifact_mapping = cast(dict[str, Any], artifact)
        _validate_artifact_keys(
            tool_name=tool_name,
            artifact=artifact_mapping,
            allowed_keys=_RAG_SOURCES_ARTIFACT_KEYS,
            required_keys=_RAG_SOURCES_ARTIFACT_KEYS,
        )
        artifact_tool_call_id = _validate_artifact_tool_call_id(
            tool_name=tool_name,
            artifact=artifact_mapping,
        )
        if not isinstance(artifact_mapping["sources"], list):
            _raise_artifact_contract(f"{tool_name} artifact.sources must be a list.")

        try:
            data = AssistantRagSourcesPayload.model_validate(
                {"sources": artifact_mapping["sources"]}
            )
        except (
            KeyError,
            TypeError,
            ValidationError,
            RegionGeometryContractError,
        ) as exc:
            raise ChatStreamArtifactContractError(
                f"{tool_name} artifact is malformed: {exc}"
            ) from exc
        return cls(tool_call_id=artifact_tool_call_id, data=data)

    def data_chunk(self, tool_call_id: str) -> DataRagSourcesChunk:
        values = {**self.data.__dict__, "tool_call_id": tool_call_id}
        data = AssistantRagSourcesData.model_construct(
            _fields_set=set(self.data.model_fields_set) | {"tool_call_id"},
            **values,
        )
        return DataRagSourcesChunk(
            id=tool_call_id,
            data=data,
        )


ParsedToolArtifact = StatementSearchSourcesArtifact | RagSourcesArtifact | ToolArtifact


@dataclass(frozen=True, slots=True)
class ToolOutputResult:
    """Application-owned final state normalized from a LangChain tool message."""

    status: Literal["success", "error"]
    output: Any
    tool_name: str
    error_text: str | None = None
    artifact: ParsedToolArtifact | None = None

    def require_known_tool_pairing(self, expected_tool_name: str) -> None:
        """Prove a known result can enter canonical assistant persistence."""

        if self.tool_name != expected_tool_name:
            raise ChatStreamArtifactContractError(
                f"Tool output expected tool {expected_tool_name!r}, but observed "
                f"{self.tool_name!r}."
            )
        if self.status == "error":
            if self.error_text is None:
                raise ChatStreamArtifactContractError(
                    f"Error output for {self.tool_name!r} requires error text."
                )
            return
        if self.status != "success":
            raise ChatStreamArtifactContractError(
                f"Tool output for {self.tool_name!r} has unsupported status "
                f"{self.status!r}."
            )
        if not _known_success_output_matches(self.tool_name, self.output):
            raise ChatStreamArtifactContractError(
                f"Successful {self.tool_name!r} output does not match its admitted "
                "application payload."
            )


@dataclass(frozen=True, slots=True)
class _ToolStep:
    tool_name: str


@dataclass(slots=True)
class ToolStepLedger:
    """Track tool lifecycle transitions that must be streamed exactly once."""

    _steps: dict[str, _ToolStep] = field(default_factory=dict, init=False)
    _completed_call_ids: set[str] = field(default_factory=set, init=False)

    def start_tool_call(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
    ) -> bool:
        """Register a validated tool input exactly once."""

        if tool_call_id in self._steps:
            return False
        self._steps[tool_call_id] = _ToolStep(tool_name=tool_name)
        return True

    def owns_tool_call(self, tool_call_id: str) -> bool:
        """Return whether first-ID-wins lifecycle state owns this call."""

        return tool_call_id in self._steps

    def is_completed(self, tool_call_id: str) -> bool:
        return tool_call_id in self._completed_call_ids

    def complete_tool_call(
        self,
        tool_call_id: str,
        output_result: ToolOutputResult,
    ) -> bool:
        """Attach output to the matching persisted tool part exactly once."""

        if tool_call_id in self._completed_call_ids:
            return False
        step = self._steps.get(tool_call_id)
        if step is None:
            raise ChatStreamArtifactContractError(
                f"Tool output for {tool_call_id!r} has no registered input."
            )
        if step.tool_name != output_result.tool_name:
            raise ChatStreamArtifactContractError(
                f"Tool output for {tool_call_id!r} expected tool "
                f"{step.tool_name!r}, but observed {output_result.tool_name!r}."
            )
        output_result.require_known_tool_pairing(step.tool_name)
        self._completed_call_ids.add(tool_call_id)
        return True

    def finish_uncompleted(self) -> int:
        """Mark started-but-unanswered tool steps complete for stream closure."""

        finished_count = 0
        for tool_call_id in self._steps:
            if tool_call_id in self._completed_call_ids:
                continue
            self._completed_call_ids.add(tool_call_id)
            finished_count += 1
        return finished_count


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
    tool_input: AssistantToolInput,
    title: str,
) -> ToolInputAvailableChunk:
    return ToolInputAvailableChunk(
        toolCallId=tool_call_id,
        toolName=tool_name,
        input=tool_input.model_dump(mode="json", exclude_unset=True),
        title=title,
    )


def stream_tool_output_chunk(
    tool_call_id: str,
    output_result: ToolOutputResult,
) -> ToolOutputAvailableChunk | ToolOutputErrorChunk:
    """Build the UI protocol event for a completed tool call."""

    if output_result.status == "error":
        return ToolOutputErrorChunk(
            toolCallId=tool_call_id,
            errorText=output_result.error_text or "",
        )
    return ToolOutputAvailableChunk(
        toolCallId=tool_call_id,
        output=_tool_output_to_stream_payload(output_result),
    )


def tool_data_chunks(
    tool_call_id: str,
    output_result: ToolOutputResult,
) -> tuple[DataStatementSearchSourceChunk | DataRagSourcesChunk, ...]:
    """Build structured source data chunks from known successful tool artifacts."""

    if output_result.status == "error":
        return ()
    if output_result.tool_name == "statement_search":
        return _statement_search_source_chunks(tool_call_id, output_result)
    if output_result.tool_name in {"read_file", "retrieve_project_context"}:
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
        f"Successful {output_result.tool_name} output requires a parsed RAG "
        "sources artifact."
    )


def tool_output_result(message: ToolMessage) -> ToolOutputResult:
    """Normalize and take ownership of tool output before stream persistence."""

    output = _owned_tool_output(message.content)
    tool_name = required_tool_name(
        getattr(message, "name", None),
        context=f"Tool message for {str(message.tool_call_id)!r}",
    )
    raw_artifact = _tool_artifact_from_message(message)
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
            artifact=raw_artifact,
        )
    parsed_artifact = _validated_success_tool_artifact(
        tool_name=tool_name,
        output=output,
        artifact=getattr(message, "artifact", None),
    )
    output = _validated_success_tool_output(tool_name=tool_name, output=output)
    return ToolOutputResult(
        status="success",
        output=output,
        tool_name=tool_name,
        artifact=parsed_artifact,
    )


def _validated_success_tool_output(*, tool_name: str, output: Any) -> Any:
    """Admit a known LangChain result once into its immutable app contract."""

    adapters: dict[str, TypeAdapter[Any]] = {
        "list_project_documents": _PROJECT_DOCUMENT_OUTPUT,
        "retrieve_project_context": _RETRIEVAL_OUTPUT,
        "read_file": _READ_FILE_OUTPUT,
        "statement_search": _STATEMENT_OUTPUT,
    }
    adapter = adapters.get(tool_name)
    if adapter is None:
        return output
    try:
        admitted = adapter.validate_python(output)
    except ValidationError as exc:
        raise ChatStreamArtifactContractError(
            f"{tool_name} output is malformed: {exc}"
        ) from exc
    if _known_success_output_matches(tool_name, admitted):
        return admitted
    if tool_name == "statement_search":
        raise ChatStreamArtifactContractError(
            "statement_search output.name_resolution is required for current "
            "successful tool results."
        )
    if tool_name == "retrieve_project_context":
        raise ChatStreamArtifactContractError(
            "retrieve_project_context output statements must use the current "
            "compact name, references, and used_by shape."
        )
    raise ChatStreamArtifactContractError(
        f"{tool_name} output does not match its admitted application payload."
    )


def _known_success_output_matches(tool_name: str, output: object) -> bool:
    if tool_name == "list_project_documents":
        return isinstance(output, tuple) and all(
            isinstance(item, AssistantProjectDocumentSummary) for item in output
        )
    if tool_name == "retrieve_project_context":
        return isinstance(output, tuple) and all(
            isinstance(item, AssistantRetrievalResult)
            and all(
                not isinstance(
                    statement,
                    AssistantHistoricalRetrievalStatementContext,
                )
                for statement in item.statements
            )
            for item in output
        )
    if tool_name == "read_file":
        return isinstance(output, AssistantDocumentMarkdownRead)
    if tool_name == "statement_search":
        return output is None or (
            isinstance(output, AssistantStatementSearchResult)
            and output.name_resolution is not None
        )
    return True


def _tool_output_to_stream_payload(output_result: ToolOutputResult) -> object:
    """Project typed app output to the pre-existing JSON/null stream spelling."""

    output_result.require_known_tool_pairing(output_result.tool_name)
    if output_result.tool_name not in _KNOWN_TOOL_NAMES:
        return output_result.output
    output = cast(AssistantToolOutput, output_result.output)
    if isinstance(output, tuple):
        return [
            item.model_dump(mode="json", by_alias=True, exclude_unset=True)
            for item in output
        ]
    if isinstance(
        output,
        (AssistantDocumentMarkdownRead, AssistantStatementSearchResult),
    ):
        return output.model_dump(mode="json", by_alias=True, exclude_unset=True)
    return output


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
    if tool_name in {"read_file", "retrieve_project_context"}:
        return RagSourcesArtifact.from_artifact(artifact, tool_name=tool_name)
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


def _raise_artifact_contract(message: str) -> NoReturn:
    raise ChatStreamArtifactContractError(message)


def _owned_tool_output(content: object) -> Any:
    """Return output detached exactly once from its integration-owned message."""

    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content
    return deepcopy(content)


def tool_step_title(tool_name: str) -> str:
    return _TOOL_STEP_TITLES.get(tool_name, f"Using {tool_name.replace('_', ' ')}")
