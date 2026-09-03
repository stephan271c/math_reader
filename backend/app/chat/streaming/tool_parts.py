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
    AssistantArxivReadOutput,
    AssistantArxivSearchOutput,
    AssistantDocumentMarkdownRead,
    AssistantProjectDocumentDisplay,
    AssistantProjectDocumentsArtifact,
    AssistantProjectDocumentsDisplayData,
    AssistantProjectDocumentsResult,
    AssistantRagSourcesPayload,
    AssistantRagSourcesData,
    AssistantExternalSourceFetchOutput,
    AssistantExternalSourceSearchOutput,
    AssistantExternalSourceStatus,
    AssistantExternalSourceToolArtifact,
    AssistantExternalSourceToolDisplayData,
    AssistantReadFileCitationSource,
    AssistantReadFileArtifact,
    AssistantReadFileDisplayData,
    AssistantRetrievalResult,
    AssistantStatementSearchSourceData,
    AssistantStatementSearchArtifact,
    AssistantStatementSearchArtifactSource,
    AssistantStatementSearchMatch,
    AssistantStatementSearchResult,
    AssistantToolInput,
    AssistantToolInputSummary,
    TOOL_DOCUMENT_DISPLAY_MAX_COUNT,
    TOOL_DOCUMENT_TITLE_MAX_CHARS,
    TOOL_RESULT_PREVIEW_MAX_CHARS,
    compact_tool_input_summary,
    safe_tool_error_text,
)
from app.chat.agent.tool.types import ToolArtifact
from app.chat.agent.tool.artifacts import retrieval_citation_refs_from_identities
from app.chat.streaming.langchain_adapter import content_to_text
from app.chat.streaming.protocol import (
    DataRagSourcesChunk,
    DataReadFileResultChunk,
    DataProjectDocumentsResultChunk,
    DataExternalSourceToolResultChunk,
    DataStatementSearchSourceChunk,
    ReasoningProviderMetadata,
    ReasoningTimingMetadata,
    ToolInputAvailableChunk,
    ToolOutputAvailableChunk,
    ToolOutputErrorChunk,
)
from app.documents.regions import RegionGeometryContractError

_TOOL_STEP_TITLES = {
    "retrieve_project_context": "Retrieving context",
    "statement_search": "Using statement search",
    "read_file": "Reading PDF text",
    "list_project_documents": "Listing documents",
    "external_source_search": "Searching external sources",
    "external_source_fetch": "Reading external source",
    "arxiv_search": "Searching arXiv",
    "arxiv_read": "Reading arXiv paper",
}
_STATEMENT_SEARCH_ARTIFACT_KEYS = frozenset(("sources",))
_RAG_SOURCES_ARTIFACT_KEYS = frozenset(("sources",))
_READ_FILE_ARTIFACT_KEYS = frozenset(
    (
        "documentId",
        "title",
        "requestedOffset",
        "requestedLimit",
        "totalLines",
        "startLine",
        "endLine",
        "truncatedBy",
        "source",
    )
)
_PROJECT_DOCUMENT_ARTIFACT_KEYS = frozenset(("documents", "truncated"))
_PROJECT_DOCUMENT_OUTPUT: TypeAdapter[AssistantProjectDocumentsResult] = TypeAdapter(
    AssistantProjectDocumentsResult
)
_RETRIEVAL_OUTPUT: TypeAdapter[tuple[AssistantRetrievalResult, ...]] = TypeAdapter(
    tuple[AssistantRetrievalResult, ...]
)
_READ_FILE_OUTPUT: TypeAdapter[AssistantDocumentMarkdownRead] = TypeAdapter(
    AssistantDocumentMarkdownRead
)
_STATEMENT_OUTPUT: TypeAdapter[AssistantStatementSearchResult] = TypeAdapter(
    AssistantStatementSearchResult
)
_EXTERNAL_SOURCE_SEARCH_OUTPUT: TypeAdapter[AssistantExternalSourceSearchOutput] = (
    TypeAdapter(AssistantExternalSourceSearchOutput)
)
_EXTERNAL_SOURCE_FETCH_OUTPUT: TypeAdapter[AssistantExternalSourceFetchOutput] = (
    TypeAdapter(AssistantExternalSourceFetchOutput)
)
_ARXIV_SEARCH_OUTPUT: TypeAdapter[AssistantArxivSearchOutput] = TypeAdapter(
    AssistantArxivSearchOutput
)
_ARXIV_READ_OUTPUT: TypeAdapter[AssistantArxivReadOutput] = TypeAdapter(
    AssistantArxivReadOutput
)
__all__ = [
    "ChatStreamArtifactContractError",
    "RagSourcesArtifact",
    "ProjectDocumentsArtifact",
    "ReadFileCitationArtifact",
    "ExternalSourcesArtifact",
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
    """Bounded admitted statement candidate source values."""

    sources: tuple[AssistantStatementSearchArtifactSource, ...]

    @classmethod
    def from_artifact(cls, artifact: Any) -> StatementSearchSourcesArtifact:
        if not isinstance(artifact, dict):
            _raise_artifact_contract("statement_search artifact must be a mapping.")
        artifact_mapping = cast(dict[str, Any], artifact)
        _validate_artifact_keys(
            tool_name="statement_search",
            artifact=artifact_mapping,
            allowed_keys=_STATEMENT_SEARCH_ARTIFACT_KEYS,
            required_keys=_STATEMENT_SEARCH_ARTIFACT_KEYS,
        )
        try:
            raw_sources = artifact_mapping["sources"]
            if not isinstance(raw_sources, list):
                _raise_artifact_contract(
                    "statement_search artifact.sources must be a list."
                )
            data = AssistantStatementSearchArtifact.model_validate(
                {"sources": raw_sources}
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

        return cls(sources=data.sources)

    def data_chunk(
        self,
        tool_call_id: str,
        *,
        source: AssistantStatementSearchArtifactSource,
        output: AssistantStatementSearchMatch,
    ) -> DataStatementSearchSourceChunk:
        values = {
            "citation_id": source.citation_id,
            "document_id": source.document_id,
            "title": _bounded_display_text(
                source.title,
                max_chars=TOOL_DOCUMENT_TITLE_MAX_CHARS,
            ),
            "statement_index": source.statement_index,
            "name": _bounded_display_text(
                source.name,
                max_chars=TOOL_DOCUMENT_TITLE_MAX_CHARS,
            ),
            "source_ref": source.source_ref,
            "target": source.target,
            "snippet": output.statement,
            "name_resolution": source.name_resolution,
        }
        data = AssistantStatementSearchSourceData.model_construct(
            _fields_set=set(values),
            **values,
        )
        return DataStatementSearchSourceChunk(
            id=tool_call_id,
            data=data,
        )


@dataclass(frozen=True, slots=True)
class RagSourcesArtifact:
    """One admitted compact RAG source value."""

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
        if not isinstance(artifact_mapping["sources"], list):
            _raise_artifact_contract(f"{tool_name} artifact.sources must be a list.")
        _require_live_rag_provenance(
            artifact_mapping["sources"],
            tool_name=tool_name,
        )

        try:
            data = AssistantRagSourcesPayload.model_validate(
                {
                    "sources": [
                        _bounded_rag_source(source)
                        for source in artifact_mapping["sources"]
                    ]
                }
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
        return cls(data=data)

    def data_chunk(self, tool_call_id: str) -> DataRagSourcesChunk:
        data = AssistantRagSourcesData.model_construct(
            _fields_set=set(self.data.model_fields_set),
            **self.data.__dict__,
        )
        return DataRagSourcesChunk(
            id=tool_call_id,
            data=data,
        )


def _require_live_rag_provenance(
    sources: list[object],
    *,
    tool_name: str,
) -> None:
    for source_index, source in enumerate(sources):
        if not isinstance(source, dict):
            continue
        for key in ("rank", "score", "markdownLocation"):
            if key not in source or source[key] is None:
                _raise_artifact_contract(
                    f"{tool_name} artifact.sources[{source_index}] requires {key}."
                )
        if not isinstance(source["markdownLocation"], dict):
            _raise_artifact_contract(
                f"{tool_name} artifact.sources[{source_index}].markdownLocation "
                "must be a mapping."
            )
        companions = source.get("companions", ())
        if not isinstance(companions, (list, tuple)):
            continue
        for companion_index, companion in enumerate(companions):
            if not isinstance(companion, dict):
                continue
            if (
                "markdownLocation" not in companion
                or companion["markdownLocation"] is None
            ):
                _raise_artifact_contract(
                    f"{tool_name} artifact.sources[{source_index}]"
                    f".companions[{companion_index}] requires markdownLocation."
                )
            if not isinstance(companion["markdownLocation"], dict):
                _raise_artifact_contract(
                    f"{tool_name} artifact.sources[{source_index}]"
                    f".companions[{companion_index}].markdownLocation must be a mapping."
                )


@dataclass(frozen=True, slots=True)
class ProjectDocumentsArtifact:
    """Internal status-bearing discovery rows used only for UI projection."""

    data: AssistantProjectDocumentsArtifact

    @classmethod
    def from_artifact(cls, artifact: Any) -> ProjectDocumentsArtifact:
        if not isinstance(artifact, dict):
            _raise_artifact_contract(
                "list_project_documents artifact must be a mapping."
            )
        artifact_mapping = cast(dict[str, Any], artifact)
        _validate_artifact_keys(
            tool_name="list_project_documents",
            artifact=artifact_mapping,
            allowed_keys=_PROJECT_DOCUMENT_ARTIFACT_KEYS,
            required_keys=_PROJECT_DOCUMENT_ARTIFACT_KEYS,
        )
        try:
            return cls(
                data=AssistantProjectDocumentsArtifact.model_validate(artifact_mapping)
            )
        except ValidationError as exc:
            raise ChatStreamArtifactContractError(
                f"list_project_documents artifact is malformed: {exc}"
            ) from exc


@dataclass(frozen=True, slots=True)
class ReadFileCitationArtifact:
    """Internal metadata paired with one successful file read."""

    data: AssistantReadFileArtifact

    @property
    def source(self) -> AssistantReadFileCitationSource | None:
        return self.data.source

    @classmethod
    def from_artifact(cls, artifact: Any) -> ReadFileCitationArtifact:
        if not isinstance(artifact, dict):
            _raise_artifact_contract("read_file artifact must be a mapping.")
        artifact_mapping = cast(dict[str, Any], artifact)
        _validate_artifact_keys(
            tool_name="read_file",
            artifact=artifact_mapping,
            allowed_keys=_READ_FILE_ARTIFACT_KEYS,
            required_keys=_READ_FILE_ARTIFACT_KEYS,
        )
        bounded_artifact = dict(artifact_mapping)
        source = bounded_artifact["source"]
        if source is not None and not isinstance(source, dict):
            _raise_artifact_contract(
                "read_file artifact.source must be a mapping or null."
            )
        title = bounded_artifact.get("title")
        if isinstance(title, str):
            bounded_artifact["title"] = _bounded_display_text(
                title,
                max_chars=TOOL_DOCUMENT_TITLE_MAX_CHARS,
            )
        if isinstance(source, dict):
            bounded_source = dict(source)
            source_title = bounded_source.get("title")
            if isinstance(source_title, str):
                bounded_source["title"] = _bounded_display_text(
                    source_title,
                    max_chars=TOOL_DOCUMENT_TITLE_MAX_CHARS,
                )
            bounded_artifact["source"] = bounded_source
        try:
            return cls(data=AssistantReadFileArtifact.model_validate(bounded_artifact))
        except (TypeError, ValidationError, RegionGeometryContractError) as exc:
            raise ChatStreamArtifactContractError(
                f"read_file artifact is malformed: {exc}"
            ) from exc


@dataclass(frozen=True, slots=True)
class ExternalSourcesArtifact:
    """Strict durable evidence for exact external-source text shown to the model."""

    data: AssistantExternalSourceToolArtifact

    @classmethod
    def from_artifact(cls, artifact: Any, *, tool_name: str) -> ExternalSourcesArtifact:
        if not isinstance(artifact, dict):
            _raise_artifact_contract(f"{tool_name} artifact must be a mapping.")
        artifact_mapping = cast(dict[str, Any], artifact)
        _validate_artifact_keys(
            tool_name=tool_name,
            artifact=artifact_mapping,
            allowed_keys=frozenset(("entries",)),
            required_keys=frozenset(("entries",)),
        )
        try:
            data = AssistantExternalSourceToolArtifact.model_validate(artifact)
        except ValidationError as exc:
            raise ChatStreamArtifactContractError(
                f"{tool_name} artifact is malformed: {exc}"
            ) from exc
        if tool_name in {"external_source_search", "external_source_fetch"} and any(
            entry.source in {"nlab", "stacks"} and entry.source_ref is None
            for entry in data.entries
        ):
            raise ChatStreamArtifactContractError(
                f"{tool_name} local-source artifact is missing its citation locator."
            )
        return cls(data=data)

    def data_chunk(
        self,
        tool_call_id: str,
        *,
        output: AssistantExternalSourceSearchOutput
        | AssistantExternalSourceFetchOutput
        | AssistantArxivSearchOutput
        | AssistantArxivReadOutput,
        result_kind: Literal["search", "fetch"] | None = None,
    ) -> DataExternalSourceToolResultChunk:
        if isinstance(output, AssistantExternalSourceSearchOutput):
            resolved_result_kind: Literal["search", "fetch"] = "search"
            statuses = tuple(
                AssistantExternalSourceStatus(
                    source=source.source,
                    status=source.status,
                )
                for source in output.sources
            )
        else:
            resolved_result_kind = result_kind or "fetch"
            statuses = ()
        return DataExternalSourceToolResultChunk(
            id=tool_call_id,
            data=AssistantExternalSourceToolDisplayData(
                result_kind=resolved_result_kind,
                entries=self.data.entries,
                source_statuses=statuses,
            ),
        )


ParsedToolArtifact = (
    StatementSearchSourcesArtifact
    | RagSourcesArtifact
    | ProjectDocumentsArtifact
    | ReadFileCitationArtifact
    | ExternalSourcesArtifact
    | ToolArtifact
)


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
    tool_input: AssistantToolInput | AssistantToolInputSummary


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
        tool_input: AssistantToolInput | AssistantToolInputSummary,
    ) -> bool:
        """Register a validated tool input exactly once."""

        if tool_call_id in self._steps:
            return False
        self._steps[tool_call_id] = _ToolStep(
            tool_name=tool_name,
            tool_input=tool_input,
        )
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
        self.validate_tool_output(tool_call_id, output_result)
        self._completed_call_ids.add(tool_call_id)
        return True

    def validate_tool_output(
        self,
        tool_call_id: str,
        output_result: ToolOutputResult,
    ) -> None:
        """Validate identity before an artifact can become a public data part."""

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
    tool_input: AssistantToolInput | AssistantToolInputSummary,
    title: str,
    part_id: str | None = None,
) -> ToolInputAvailableChunk:
    return ToolInputAvailableChunk(
        toolCallId=tool_call_id,
        toolName=tool_name,
        input=(
            tool_input
            if isinstance(tool_input, AssistantToolInputSummary)
            else compact_tool_input_summary(tool_input)
        ),
        title=title,
        providerMetadata=(
            None
            if part_id is None
            else ReasoningProviderMetadata(
                mathReader=ReasoningTimingMetadata(partId=part_id)
            )
        ),
    )


def stream_tool_output_chunk(
    tool_call_id: str,
    output_result: ToolOutputResult,
) -> ToolOutputAvailableChunk | ToolOutputErrorChunk:
    """Build the UI protocol event for a completed tool call."""

    if output_result.status == "error":
        return ToolOutputErrorChunk(
            toolCallId=tool_call_id,
            errorText=safe_tool_error_text(output_result.error_text),
        )
    return ToolOutputAvailableChunk(
        toolCallId=tool_call_id,
        output=None,
    )


def tool_data_chunks(
    tool_call_id: str,
    output_result: ToolOutputResult,
    *,
    current_pdf_document_id: str | None = None,
) -> tuple[
    DataStatementSearchSourceChunk
    | DataRagSourcesChunk
    | DataReadFileResultChunk
    | DataProjectDocumentsResultChunk
    | DataExternalSourceToolResultChunk,
    ...,
]:
    """Build structured source data chunks from known successful tool artifacts."""

    if output_result.status == "error":
        return ()
    if output_result.tool_name == "statement_search":
        return _statement_search_source_chunks(tool_call_id, output_result)
    if output_result.tool_name == "read_file":
        artifact = _required_read_file_artifact(output_result)
        return (
            _read_file_result_chunk(
                tool_call_id,
                output_result,
                current_pdf_document_id=current_pdf_document_id,
                artifact=artifact,
            ),
        )
    if output_result.tool_name == "retrieve_project_context":
        return (_required_rag_sources_artifact(output_result).data_chunk(tool_call_id),)
    if output_result.tool_name == "list_project_documents":
        return (
            _project_documents_result_chunk(
                tool_call_id,
                output_result,
                artifact=_required_project_documents_artifact(output_result),
            ),
        )
    if output_result.tool_name in {"external_source_search", "external_source_fetch"}:
        output = output_result.output
        if not isinstance(
            output,
            (AssistantExternalSourceSearchOutput, AssistantExternalSourceFetchOutput),
        ):
            _raise_artifact_contract(
                f"Successful {output_result.tool_name} projection requires admitted output."
            )
        return (
            _required_external_source_artifact(output_result).data_chunk(
                tool_call_id,
                output=output,
            ),
        )
    if output_result.tool_name in {"arxiv_search", "arxiv_read"}:
        output = output_result.output
        if not isinstance(
            output, (AssistantArxivSearchOutput, AssistantArxivReadOutput)
        ):
            _raise_artifact_contract(
                f"Successful {output_result.tool_name} projection requires admitted output."
            )
        return (
            _required_external_source_artifact(output_result).data_chunk(
                tool_call_id,
                output=output,
                result_kind=(
                    "search" if output_result.tool_name == "arxiv_search" else "fetch"
                ),
            ),
        )
    return ()


def _statement_search_source_chunks(
    tool_call_id: str,
    output_result: ToolOutputResult,
) -> tuple[DataStatementSearchSourceChunk, ...]:
    parsed_artifact = _required_statement_search_sources_artifact(output_result)
    if not isinstance(output_result.output, AssistantStatementSearchResult):
        _raise_artifact_contract(
            "Successful statement_search source projection requires its admitted output."
        )
    return tuple(
        parsed_artifact.data_chunk(
            tool_call_id,
            source=source,
            output=match,
        )
        for source, match in zip(
            parsed_artifact.sources,
            output_result.output.matches,
        )
    )


def _read_file_result_chunk(
    tool_call_id: str,
    output_result: ToolOutputResult,
    *,
    current_pdf_document_id: str | None,
    artifact: ReadFileCitationArtifact,
) -> DataReadFileResultChunk:
    output = output_result.output
    if not isinstance(output, AssistantDocumentMarkdownRead):
        _raise_artifact_contract(
            "Successful read_file display projection requires its admitted output."
        )
    data = AssistantReadFileDisplayData(
        document_title=_bounded_display_text(
            artifact.data.title,
            max_chars=TOOL_DOCUMENT_TITLE_MAX_CHARS,
        ),
        show_document_label=(
            current_pdf_document_id is not None
            and artifact.data.document_id != current_pdf_document_id
        ),
        requested_offset=artifact.data.requested_offset,
        requested_limit=artifact.data.requested_limit,
        start_line=artifact.data.start_line,
        end_line=artifact.data.end_line,
        total_lines=artifact.data.total_lines,
        preview=_bounded_preview(output.text),
        source=artifact.source,
    )
    return DataReadFileResultChunk(id=tool_call_id, data=data)


def _project_documents_result_chunk(
    tool_call_id: str,
    output_result: ToolOutputResult,
    *,
    artifact: ProjectDocumentsArtifact,
) -> DataProjectDocumentsResultChunk:
    output = output_result.output
    if not isinstance(output, AssistantProjectDocumentsResult):
        _raise_artifact_contract(
            "Successful list_project_documents display projection requires its admitted output."
        )
    displayed = artifact.data.documents[:TOOL_DOCUMENT_DISPLAY_MAX_COUNT]
    data = AssistantProjectDocumentsDisplayData(
        document_count=len(artifact.data.documents),
        documents=tuple(
            AssistantProjectDocumentDisplay(
                title=_bounded_display_text(
                    document.title,
                    max_chars=TOOL_DOCUMENT_TITLE_MAX_CHARS,
                ),
                status=document.status,
            )
            for document in displayed
        ),
        omitted_count=len(artifact.data.documents) - len(displayed),
        truncated=artifact.data.truncated,
    )
    return DataProjectDocumentsResultChunk(id=tool_call_id, data=data)


def _bounded_display_text(value: str, *, max_chars: int) -> str:
    normalized = " ".join(value.split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 1].rstrip() + "…"


def _bounded_preview(
    value: str,
    *,
    max_chars: int = TOOL_RESULT_PREVIEW_MAX_CHARS,
) -> str:
    if len(value) <= max_chars:
        return value
    return value[: max_chars - 1].rstrip() + "…"


def _bounded_rag_source(value: object) -> object:
    if not isinstance(value, dict):
        return value
    bounded = dict(value)
    title = bounded.get("title")
    if isinstance(title, str):
        bounded["title"] = _bounded_display_text(
            title,
            max_chars=TOOL_DOCUMENT_TITLE_MAX_CHARS,
        )
    return bounded


def _required_statement_search_sources_artifact(
    output_result: ToolOutputResult,
) -> StatementSearchSourcesArtifact:
    artifact = output_result.artifact
    if isinstance(artifact, StatementSearchSourcesArtifact):
        return artifact
    _raise_artifact_contract(
        "Successful statement_search output requires a "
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


def _required_read_file_artifact(
    output_result: ToolOutputResult,
) -> ReadFileCitationArtifact:
    artifact = output_result.artifact
    if isinstance(artifact, ReadFileCitationArtifact):
        return artifact
    _raise_artifact_contract(
        "Successful read_file output requires a parsed read citation artifact."
    )


def _required_project_documents_artifact(
    output_result: ToolOutputResult,
) -> ProjectDocumentsArtifact:
    artifact = output_result.artifact
    if isinstance(artifact, ProjectDocumentsArtifact):
        return artifact
    _raise_artifact_contract(
        "Successful list_project_documents output requires a parsed document artifact."
    )


def _required_external_source_artifact(
    output_result: ToolOutputResult,
) -> ExternalSourcesArtifact:
    artifact = output_result.artifact
    if isinstance(artifact, ExternalSourcesArtifact):
        return artifact
    _raise_artifact_contract(
        f"Successful {output_result.tool_name} output requires a parsed "
        "external-source artifact."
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
    output = _validated_success_tool_output(tool_name=tool_name, output=output)
    parsed_artifact = _validated_success_tool_artifact(
        tool_name=tool_name,
        artifact=getattr(message, "artifact", None),
    )
    if tool_name == "retrieve_project_context":
        assert isinstance(output, tuple)
        assert isinstance(parsed_artifact, RagSourcesArtifact)
        sources = parsed_artifact.data.sources
        expected_refs = retrieval_citation_refs_from_identities(
            [(source.document_id, source.chunk_id) for source in sources]
        )
        if len(output) != len(sources) or any(
            source.rank != rank
            or source.document_id != result.document_id
            or source.source_ref != result.source_ref
            or source.source_ref != expected_ref.source_ref
            or source.citation_id != f"{source.document_id}:chunk:{source.chunk_id}"
            for rank, (result, source, expected_ref) in enumerate(
                zip(output, sources, expected_refs, strict=True),
                start=1,
            )
        ):
            _raise_artifact_contract(
                "retrieve_project_context artifact source order or identity "
                "does not match model output."
            )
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
        "external_source_search": _EXTERNAL_SOURCE_SEARCH_OUTPUT,
        "external_source_fetch": _EXTERNAL_SOURCE_FETCH_OUTPUT,
        "arxiv_search": _ARXIV_SEARCH_OUTPUT,
        "arxiv_read": _ARXIV_READ_OUTPUT,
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
        return isinstance(output, AssistantProjectDocumentsResult)
    if tool_name == "retrieve_project_context":
        return isinstance(output, tuple) and all(
            isinstance(item, AssistantRetrievalResult) for item in output
        )
    if tool_name == "read_file":
        return isinstance(output, AssistantDocumentMarkdownRead)
    if tool_name == "statement_search":
        return isinstance(output, AssistantStatementSearchResult)
    if tool_name == "external_source_search":
        return isinstance(output, AssistantExternalSourceSearchOutput)
    if tool_name == "external_source_fetch":
        return isinstance(output, AssistantExternalSourceFetchOutput)
    if tool_name == "arxiv_search":
        return isinstance(output, AssistantArxivSearchOutput)
    if tool_name == "arxiv_read":
        return isinstance(output, AssistantArxivReadOutput)
    return True


def _tool_artifact_from_message(message: ToolMessage) -> ToolArtifact | None:
    artifact = getattr(message, "artifact", None)
    if not isinstance(artifact, dict):
        return None
    return cast(ToolArtifact, artifact)


def _validated_success_tool_artifact(
    *,
    tool_name: str,
    artifact: Any,
) -> ParsedToolArtifact | None:
    if tool_name == "statement_search":
        return StatementSearchSourcesArtifact.from_artifact(artifact)
    if tool_name == "read_file":
        return ReadFileCitationArtifact.from_artifact(artifact)
    if tool_name == "retrieve_project_context":
        return RagSourcesArtifact.from_artifact(artifact, tool_name=tool_name)
    if tool_name == "list_project_documents":
        return ProjectDocumentsArtifact.from_artifact(artifact)
    if tool_name in {
        "external_source_search",
        "external_source_fetch",
        "arxiv_search",
        "arxiv_read",
    }:
        return ExternalSourcesArtifact.from_artifact(
            artifact,
            tool_name=tool_name,
        )
    if not isinstance(artifact, dict):
        return None
    return cast(ToolArtifact, artifact)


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
    return _TOOL_STEP_TITLES.get(tool_name, "Unavailable tool")
