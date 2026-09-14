"""Tool streaming and persistence contracts for chat assistant responses.

Known tool artifacts are validated here before they become source data chunks
or persisted UI parts. Unknown tools still stream their raw output, but do not
create structured source events unless a contract is defined in this module.
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal, NoReturn, cast

from langchain_core.messages import ToolMessage
from pydantic import TypeAdapter, ValidationError

from app.chat.agent.tool.artifacts import retrieval_citation_refs_from_identities
from app.chat.agent.tool.types import ToolArtifact
from app.chat.assistant_payloads import (
    TOOL_DOCUMENT_TITLE_MAX_CHARS,
    TOOL_RESULT_PREVIEW_MAX_CHARS,
    AssistantArxivSearchOutput,
    AssistantExternalReadFileArtifact,
    AssistantExternalSourceSearchOutput,
    AssistantExternalSourceStatus,
    AssistantExternalSourceToolArtifact,
    AssistantExternalSourceToolDisplayData,
    AssistantRagSourcesData,
    AssistantRagSourcesPayload,
    AssistantReadFileArtifact,
    AssistantReadFileCitationSource,
    AssistantReadFileDisplayData,
    AssistantReadFileResultArtifact,
    AssistantSavedArtifactReceipt,
    AssistantSavedArtifactDisplayData,
    AssistantRetrievalResult,
    AssistantStatementSearchArtifact,
    AssistantStatementSearchArtifactSource,
    AssistantStatementSearchMatch,
    AssistantStatementSearchResult,
    AssistantStatementSearchSourceData,
    AssistantToolInput,
    AssistantToolInputSummary,
    compact_tool_input_summary,
    safe_tool_error_text,
)
from app.chat.streaming.langchain_adapter import content_to_text
from app.chat.streaming.protocol import (
    DataCitationExclusionsChunk,
    DataExternalSourceToolResultChunk,
    DataRagSourcesChunk,
    DataReadFileResultChunk,
    DataSavedArtifactResultChunk,
    DataStatementSearchSourceChunk,
    ReasoningProviderMetadata,
    ReasoningTimingMetadata,
    ToolInputAvailableChunk,
    ToolOutputAvailableChunk,
    ToolOutputErrorChunk,
)
from app.documents.regions import RegionGeometryContractError
from app.external_sources.citations import CITABLE_EXTERNAL_SOURCES
from app.projects.artifact_citations import (
    ArtifactCitationProvenance,
    ArtifactExternalEvidence,
    ArtifactReadEvidence,
    ArtifactRetrievalEvidence,
    ArtifactStatementEvidence,
)

_TOOL_STEP_TITLES = {
    "ls": "Listing files",
    "read_file": "Reading file",
    "write_file": "Saving file",
    "edit_file": "Editing file",
    "search_project": "Searching project",
    "search_statements": "Searching statements",
    "search_external_sources": "Searching external sources",
    "search_arxiv": "Searching arXiv",
}
_STATEMENT_SEARCH_ARTIFACT_KEYS = frozenset(("sources",))
_RAG_SOURCES_ARTIFACT_KEYS = frozenset(("sources",))
_RETRIEVAL_OUTPUT: TypeAdapter[tuple[AssistantRetrievalResult, ...]] = TypeAdapter(
    tuple[AssistantRetrievalResult, ...]
)
_READ_FILE_ARTIFACT: TypeAdapter[AssistantReadFileResultArtifact] = TypeAdapter(
    AssistantReadFileResultArtifact
)
_STATEMENT_OUTPUT: TypeAdapter[AssistantStatementSearchResult] = TypeAdapter(
    AssistantStatementSearchResult
)
_EXTERNAL_SOURCE_SEARCH_OUTPUT: TypeAdapter[AssistantExternalSourceSearchOutput] = (
    TypeAdapter(AssistantExternalSourceSearchOutput)
)
_ARXIV_SEARCH_OUTPUT: TypeAdapter[AssistantArxivSearchOutput] = TypeAdapter(
    AssistantArxivSearchOutput
)
__all__ = [
    "ChatStreamArtifactContractError",
    "RagSourcesArtifact",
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
            _raise_artifact_contract("search_statements artifact must be a mapping.")
        artifact_mapping = cast(dict[str, Any], artifact)
        _validate_artifact_keys(
            tool_name="search_statements",
            artifact=artifact_mapping,
            allowed_keys=_STATEMENT_SEARCH_ARTIFACT_KEYS,
            required_keys=_STATEMENT_SEARCH_ARTIFACT_KEYS,
        )
        try:
            raw_sources = artifact_mapping["sources"]
            if not isinstance(raw_sources, list):
                _raise_artifact_contract(
                    "search_statements artifact.sources must be a list."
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
                f"search_statements artifact is malformed: {exc}"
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


@dataclass(frozen=True, slots=True)
class ReadFileCitationArtifact:
    """Internal metadata paired with one successful file read."""

    data: AssistantReadFileArtifact

    @property
    def source(self) -> AssistantReadFileCitationSource | None:
        return self.data.source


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
        if any(
            entry.source in CITABLE_EXTERNAL_SOURCES and entry.source_ref is None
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
        output: AssistantExternalSourceSearchOutput | AssistantArxivSearchOutput | str,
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
    | ReadFileCitationArtifact
    | ExternalSourcesArtifact
    | AssistantSavedArtifactReceipt
    | ArtifactCitationProvenance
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
    | DataExternalSourceToolResultChunk
    | DataSavedArtifactResultChunk
    | DataCitationExclusionsChunk,
    ...,
]:
    """Build structured source data chunks from known successful tool artifacts."""

    if isinstance(output_result.artifact, AssistantSavedArtifactReceipt):
        return (_saved_artifact_chunk(tool_call_id, output_result.artifact),)
    if output_result.status == "error":
        return ()
    if output_result.tool_name == "read_file":
        artifact = output_result.artifact
        if isinstance(artifact, ArtifactCitationProvenance):
            return _provenance_source_chunks(
                tool_call_id,
                artifact,
                current_pdf_document_id=current_pdf_document_id,
            )
        if isinstance(artifact, ReadFileCitationArtifact):
            return (
                _read_file_result_chunk(
                    tool_call_id,
                    output_result,
                    current_pdf_document_id=current_pdf_document_id,
                    artifact=artifact,
                ),
            )
        if isinstance(artifact, ExternalSourcesArtifact):
            return (artifact.data_chunk(tool_call_id, output="", result_kind="fetch"),)
        return ()
    if output_result.tool_name == "search_statements":
        return _statement_search_source_chunks(tool_call_id, output_result)
    if output_result.tool_name == "search_project":
        return (_required_rag_sources_artifact(output_result).data_chunk(tool_call_id),)
    if output_result.tool_name == "search_external_sources":
        output = output_result.output
        if not isinstance(
            output,
            AssistantExternalSourceSearchOutput,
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
    if output_result.tool_name == "search_arxiv":
        output = output_result.output
        if not isinstance(output, AssistantArxivSearchOutput):
            _raise_artifact_contract(
                f"Successful {output_result.tool_name} projection requires admitted output."
            )
        return (
            _required_external_source_artifact(output_result).data_chunk(
                tool_call_id,
                output=output,
                result_kind="search",
            ),
        )
    return ()


def _saved_artifact_chunk(
    tool_call_id: str,
    receipt: AssistantSavedArtifactReceipt,
) -> DataSavedArtifactResultChunk:
    return DataSavedArtifactResultChunk(
        id=tool_call_id,
        data=AssistantSavedArtifactDisplayData.model_validate(
            receipt.model_dump(mode="python", exclude={"kind"})
        ),
    )


def _provenance_source_chunks(
    tool_call_id: str,
    provenance: ArtifactCitationProvenance,
    *,
    current_pdf_document_id: str | None,
) -> tuple[
    DataReadFileResultChunk
    | DataRagSourcesChunk
    | DataStatementSearchSourceChunk
    | DataExternalSourceToolResultChunk
    | DataCitationExclusionsChunk,
    ...,
]:
    chunks = []
    for evidence in provenance.unambiguous_sources():
        if isinstance(evidence, ArtifactReadEvidence):
            chunks.append(
                _read_file_result_chunk(
                    tool_call_id,
                    ToolOutputResult(
                        tool_name="read_file",
                        status="success",
                        output=evidence.exact_model_visible_text,
                    ),
                    current_pdf_document_id=current_pdf_document_id,
                    artifact=ReadFileCitationArtifact(data=evidence.artifact),
                )
            )
        elif isinstance(evidence, ArtifactRetrievalEvidence):
            chunks.append(
                DataRagSourcesChunk(
                    id=tool_call_id,
                    data=AssistantRagSourcesData(sources=(evidence.source,)),
                )
            )
        elif isinstance(evidence, ArtifactStatementEvidence):
            chunks.append(
                DataStatementSearchSourceChunk(id=tool_call_id, data=evidence.source)
            )
        elif isinstance(evidence, ArtifactExternalEvidence):
            chunks.append(
                DataExternalSourceToolResultChunk(
                    id=tool_call_id,
                    data=AssistantExternalSourceToolDisplayData(
                        entries=(evidence.entry,),
                        result_kind=evidence.entry.result_kind,
                    ),
                )
            )
    exclusions = provenance.citation_exclusions()
    if exclusions.canonical_ids or exclusions.aliases:
        chunks.append(DataCitationExclusionsChunk(id=tool_call_id, data=exclusions))
    return tuple(chunks)


def _statement_search_source_chunks(
    tool_call_id: str,
    output_result: ToolOutputResult,
) -> tuple[DataStatementSearchSourceChunk, ...]:
    parsed_artifact = _required_statement_search_sources_artifact(output_result)
    if not isinstance(output_result.output, AssistantStatementSearchResult):
        _raise_artifact_contract(
            "Successful search_statements source projection requires its admitted output."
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
    if not isinstance(output, str):
        _raise_artifact_contract(
            "Successful read_file display projection requires text output."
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
        requested_start_line=artifact.data.requested_start_line,
        effective_limit=artifact.data.effective_limit,
        start_line=artifact.data.start_line,
        end_line=artifact.data.end_line,
        total_lines=artifact.data.total_lines,
        preview=_bounded_preview(
            artifact.data.exact_source_text
            if artifact.data.exact_source_text is not None
            else output
        ),
        source=artifact.source,
    )
    return DataReadFileResultChunk(id=tool_call_id, data=data)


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
        "Successful search_statements output requires a "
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
    if tool_name == "search_project":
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
                "search_project artifact source order or identity "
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
        "search_project": _RETRIEVAL_OUTPUT,
        "search_statements": _STATEMENT_OUTPUT,
        "search_external_sources": _EXTERNAL_SOURCE_SEARCH_OUTPUT,
        "search_arxiv": _ARXIV_SEARCH_OUTPUT,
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
    if tool_name == "search_project":
        raise ChatStreamArtifactContractError(
            "search_project output statements must use the current "
            "compact name, references, and used_by shape."
        )
    raise ChatStreamArtifactContractError(
        f"{tool_name} output does not match its admitted application payload."
    )


def _known_success_output_matches(tool_name: str, output: object) -> bool:
    if tool_name == "search_project":
        return isinstance(output, tuple) and all(
            isinstance(item, AssistantRetrievalResult) for item in output
        )
    if tool_name == "search_statements":
        return isinstance(output, AssistantStatementSearchResult)
    if tool_name == "search_external_sources":
        return isinstance(output, AssistantExternalSourceSearchOutput)
    if tool_name == "search_arxiv":
        return isinstance(output, AssistantArxivSearchOutput)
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
    if (
        tool_name == "read_file"
        and isinstance(artifact, dict)
        and artifact.get("kind") == "saved_artifact_read"
    ):
        try:
            return ArtifactCitationProvenance.model_validate(
                artifact["citation_provenance"]
            )
        except (KeyError, ValidationError) as exc:
            raise ChatStreamArtifactContractError(
                f"read_file saved citation provenance is malformed: {exc}"
            ) from exc
    if tool_name == "search_statements":
        return StatementSearchSourcesArtifact.from_artifact(artifact)
    if (
        tool_name == "read_file"
        and isinstance(artifact, dict)
        and artifact.get("kind") in {"project", "external"}
    ):
        if isinstance(artifact, dict) and artifact.get("kind") == "project":
            artifact = dict(artifact)
            title = artifact.get("title")
            if isinstance(title, str):
                artifact["title"] = _bounded_display_text(
                    title, max_chars=TOOL_DOCUMENT_TITLE_MAX_CHARS
                )
            source = artifact.get("source")
            if isinstance(source, dict) and isinstance(source.get("title"), str):
                artifact["source"] = {
                    **source,
                    "title": _bounded_display_text(
                        source["title"], max_chars=TOOL_DOCUMENT_TITLE_MAX_CHARS
                    ),
                }
        try:
            admitted = _READ_FILE_ARTIFACT.validate_python(artifact)
        except (TypeError, ValidationError, RegionGeometryContractError) as exc:
            raise ChatStreamArtifactContractError(
                f"read_file artifact is malformed: {exc}"
            ) from exc
        if isinstance(admitted, AssistantReadFileArtifact):
            return ReadFileCitationArtifact(data=admitted)
        assert isinstance(admitted, AssistantExternalReadFileArtifact)
        if any(
            entry.source in CITABLE_EXTERNAL_SOURCES and entry.source_ref is None
            for entry in admitted.entries
        ):
            _raise_artifact_contract(
                "read_file local-source artifact is missing its citation locator."
            )
        return ExternalSourcesArtifact(data=admitted)
    if (
        tool_name in {"write_file", "edit_file"}
        and isinstance(artifact, dict)
        and artifact.get("kind") == "saved_artifact"
    ):
        try:
            return AssistantSavedArtifactReceipt.model_validate(artifact)
        except ValidationError as exc:
            raise ChatStreamArtifactContractError(
                f"{tool_name} saved artifact receipt is malformed: {exc}"
            ) from exc
    if tool_name == "search_project":
        return RagSourcesArtifact.from_artifact(artifact, tool_name=tool_name)
    if tool_name in {
        "search_external_sources",
        "search_arxiv",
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
