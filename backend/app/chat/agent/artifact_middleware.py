"""Carry exact virtual-file evidence through Deep Agents' native tool messages."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import BaseMessage, ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from app.chat.agent.project_files.provenance import (
    artifact_write_provenance,
    capture_file_artifacts,
    current_artifact_write_provenance,
    record_file_artifact,
)
from app.chat.assistant_payloads import (
    TOOL_DOCUMENT_TITLE_MAX_CHARS,
    AssistantExternalSourceToolArtifact,
    AssistantRagSourcesPayload,
    AssistantReadFileArtifact,
    AssistantSavedArtifactReceipt,
    AssistantStatementSearchArtifact,
    AssistantStatementSearchResult,
    AssistantStatementSearchSourceData,
)
from app.projects.artifact_citations import (
    ArtifactCitationProvenance,
    ArtifactExternalEvidence,
    ArtifactReadEvidence,
    ArtifactRetrievalEvidence,
    ArtifactStatementEvidence,
    ArtifactTaskResult,
)


class ArtifactProvenanceMiddleware(AgentMiddleware):
    """Attach backend receipts/evidence without re-reading mutable source files.

    Context variables scope each capture to one invocation, including concurrent
    tool calls. A successful backend write has committed before its receipt is
    attached, so stopping the subsequent assistant response cannot undo it.
    """

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        with (
            artifact_write_provenance(_available_provenance(request)),
            capture_file_artifacts() as artifacts,
        ):
            result = await handler(request)
        result = _attach_artifact(result, request, artifacts)
        _share_source_evidence(result)
        return result

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        with (
            artifact_write_provenance(_available_provenance(request)),
            capture_file_artifacts() as artifacts,
        ):
            result = handler(request)
        result = _attach_artifact(result, request, artifacts)
        _share_source_evidence(result)
        return result


def _available_provenance(request: ToolCallRequest) -> ArtifactCitationProvenance:
    inherited = current_artifact_write_provenance() or ArtifactCitationProvenance()
    # Only writes and delegation consume historical evidence. Every tool still
    # captures its own result and shares newly observed sources with its parent.
    if request.tool_call["name"] not in {"write_file", "edit_file", "task"}:
        return inherited
    return provenance_from_messages(request.state["messages"]).with_additional(
        inherited
    )


def _share_source_evidence(result: ToolMessage | Command[Any]) -> None:
    messages = (
        [result]
        if isinstance(result, ToolMessage)
        else result.update.get("messages", [])
        if isinstance(result.update, dict)
        else []
    )
    provenance = provenance_from_messages(messages)
    if provenance.sources:
        # The child capture has closed; this reaches an enclosing task capture.
        record_file_artifact(
            {
                "kind": "source_evidence",
                "citation_provenance": provenance.model_dump(
                    mode="json", by_alias=True
                ),
            }
        )


def provenance_from_messages(
    messages: Sequence[BaseMessage],
) -> ArtifactCitationProvenance:
    """Admit retained source artifacts and explicitly read note provenance.

    Earlier turns may supply evidence when saving a previous answer. Reused
    compact refs are retained as conflicts and omitted from citation rendering.
    Reading an existing note restores its durable original evidence, while its
    generated Markdown cannot create evidence of its own.
    """
    provenance = ArtifactCitationProvenance()
    for message in messages:
        if not isinstance(message, ToolMessage) or message.status == "error":
            continue
        artifact = message.artifact
        if not isinstance(artifact, dict):
            continue
        if artifact.get("kind") in {"saved_artifact_read", "saved_artifacts"}:
            observed = ArtifactCitationProvenance.model_validate(
                artifact["citation_provenance"]
            )
        elif artifact.get("kind") == "project":
            read_artifact = _read_artifact(artifact)
            observed = ArtifactCitationProvenance(
                sources=(
                    ArtifactReadEvidence(
                        artifact=read_artifact,
                        exact_model_visible_text=_original_read_text(
                            message, read_artifact
                        ),
                    ),
                )
            )
        elif "entries" in artifact and message.name in {
            "read_file",
            "read_source",
            "search_external_sources",
            "search_arxiv",
        }:
            admitted = AssistantExternalSourceToolArtifact.model_validate(
                {"entries": artifact["entries"]}
            )
            observed = ArtifactCitationProvenance(
                sources=tuple(
                    ArtifactExternalEvidence(entry=entry)
                    for entry in admitted.entries
                    if entry.source_ref is not None or entry.source == "arxiv"
                )
            )
        elif message.name == "search_project":
            sources = AssistantRagSourcesPayload.model_validate(artifact).sources
            observed = ArtifactCitationProvenance(
                sources=tuple(
                    ArtifactRetrievalEvidence(source=source) for source in sources
                )
            )
        elif message.name == "search_statements":
            sources = AssistantStatementSearchArtifact.model_validate(artifact).sources
            output = AssistantStatementSearchResult.model_validate_json(
                _message_text(message)
            )
            observed = ArtifactCitationProvenance(
                sources=tuple(
                    ArtifactStatementEvidence(
                        source=AssistantStatementSearchSourceData.model_validate(
                            {
                                "citationId": source.citation_id,
                                "sourceRef": source.source_ref,
                                "documentId": source.document_id,
                                "title": source.title,
                                "statementIndex": source.statement_index,
                                "name": source.name,
                                "target": source.target,
                                "snippet": match.statement,
                                "name_resolution": source.name_resolution,
                            }
                        )
                    )
                    for source, match in zip(sources, output.matches, strict=True)
                )
            )
        else:
            continue
        provenance = provenance.with_additional(observed)
    return provenance


def _message_text(message: ToolMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    return "\n".join(
        block if isinstance(block, str) else block.get("text", "")
        for block in message.content
    )


def _read_artifact(artifact: dict[str, Any]) -> AssistantReadFileArtifact:
    title = " ".join(artifact["title"].split())[:TOOL_DOCUMENT_TITLE_MAX_CHARS]
    return AssistantReadFileArtifact.model_validate(
        {
            **artifact,
            "title": title,
            "source": (
                {**artifact["source"], "title": title}
                if artifact["source"] is not None
                else None
            ),
        }
    )


def _original_read_text(
    message: ToolMessage, artifact: AssistantReadFileArtifact
) -> str:
    if artifact.exact_source_text is not None:
        return artifact.exact_source_text
    text = _message_text(message)
    if message.name == "read_source":
        output = json.loads(text)
        return output["text"]
    return text


def _attach_artifact(
    result: ToolMessage | Command[Any],
    request: ToolCallRequest,
    artifacts: list[dict[str, Any]],
) -> ToolMessage | Command[Any]:
    if not artifacts:
        return result
    if request.tool_call["name"] == "task":
        receipts = []
        provenance = ArtifactCitationProvenance()
        for captured in artifacts:
            if captured["kind"] == "saved_artifact":
                receipts.append(AssistantSavedArtifactReceipt.model_validate(captured))
            elif captured["kind"] == "source_evidence":
                provenance = provenance.with_additional(
                    ArtifactCitationProvenance.model_validate(
                        captured["citation_provenance"]
                    )
                )
        artifact = ArtifactTaskResult(
            receipts=tuple(receipts),
            citation_provenance=(
                ArtifactCitationProvenance()
                if isinstance(result, ToolMessage) and result.status == "error"
                else provenance
            ),
        ).model_dump(mode="json", by_alias=True)
    else:
        if len(artifacts) != 1:
            raise RuntimeError(
                "A virtual file tool must emit exactly one result artifact."
            )
        artifact = artifacts[0]
    if isinstance(result, ToolMessage):
        if result.status == "error" and artifact.get("kind") != "saved_artifacts":
            return result
        return _with_read_citation_metadata(result, artifact)
    if isinstance(result.update, dict):
        messages = result.update.get("messages", [])
        return replace(
            result,
            update={
                **result.update,
                "messages": [
                    _with_read_citation_metadata(message, artifact)
                    if isinstance(message, ToolMessage)
                    and message.tool_call_id == request.tool_call["id"]
                    and message.status != "error"
                    else message
                    for message in messages
                ],
            },
        )
    raise RuntimeError("A virtual file tool result must contain its ToolMessage.")


def _with_read_citation_metadata(
    message: ToolMessage, artifact: dict[str, Any]
) -> ToolMessage:
    references: list[str] = []
    if message.name == "read_file":
        if artifact.get("kind") == "project" and artifact["source"] is not None:
            references = [artifact["source"]["citationId"]]
        elif artifact.get("kind") == "external":
            references = [
                entry["source_ref"]
                for entry in artifact["entries"]
                if entry.get("source_ref")
            ]
    updates: dict[str, Any] = {"artifact": artifact}
    if references:
        metadata = "\n\nCitation references: " + ", ".join(
            f"[source:{reference}]" for reference in references
        )
        updates["content"] = _message_text(message) + metadata
    return message.model_copy(update=updates)
