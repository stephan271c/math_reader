from __future__ import annotations

import json

import pytest
from langchain_core.messages import ToolMessage

from app.chat.agent.tool.registration import canonicalize_pdf_chat_tool_input
from app.chat.context.assistant_metadata import AssistantUiPartV2
from app.chat.streaming.mapper import AssistantStreamState
from app.chat.streaming.tool_parts import (
    ChatStreamArtifactContractError,
    RagSourcesArtifact,
    StatementSearchSourcesArtifact,
    ToolOutputResult,
    tool_data_chunks,
    tool_output_result,
)


def _statement_output() -> dict[str, object]:
    location = {
        "start_line": 20,
        "end_line": 22,
        "start_offset": None,
        "end_offset": None,
    }
    return {
        "document_id": "doc-1",
        "document_title": "Doc One",
        "name": "Lemma 4.4",
        "statement": "A lemma.",
        "proof": None,
        "markdown_location": location,
        "proof_markdown_location": location,
        "equations": [],
        "references": [],
        "used_by": [],
        "name_resolution": {
            "method": "exact",
            "type_match_method": None,
            "ambiguous": False,
            "candidate_count": 1,
        },
    }


def _retrieval_output() -> list[dict[str, object]]:
    return [
        {
            "document_id": "doc-1",
            "document_title": "Doc One",
            "document_ref": "D1",
            "chunk_id": "chunk_001",
            "source_ref": "chunk_001",
            "citation_id": "doc-1:chunk:chunk_001",
            "score": 0.9,
            "text": "Chunk preview",
            "markdown_location": {
                "start_line": 20,
                "end_line": 30,
                "start_offset": None,
                "end_offset": None,
            },
            "statements": [],
        }
    ]


def _dump_parts(parts: tuple[AssistantUiPartV2, ...]) -> list[dict[str, object]]:
    return [
        part.model_dump(mode="json", by_alias=True, exclude_unset=True)
        for part in parts
    ]


def _rag_source(**overrides: object) -> dict[str, object]:
    source: dict[str, object] = {
        "sourceId": "doc-1:chunk:chunk_001",
        "sourceRef": "chunk_001",
        "documentId": "doc-1",
        "documentRef": "D1",
        "documentTitle": "Doc One",
        "chunkId": "chunk_001",
        "citationId": "doc-1:chunk:chunk_001",
        "title": "Doc One",
        "pageIndices": [2],
        "markdownStartLine": 20,
        "markdownEndLine": 30,
        "line_regions": [],
        "pdf_regions": [],
        "snippet": "Chunk preview",
    }
    return source | overrides


def _statement_target(**overrides: object) -> dict[str, object]:
    target: dict[str, object] = {
        "kind": "statement",
        "label": "Highlight statement",
        "page_indices": [2],
        "line_regions": [],
        "pdf_regions": [],
    }
    return target | overrides


def _rag_artifact(**overrides: object) -> dict[str, object]:
    artifact: dict[str, object] = {"toolCallId": None, "sources": []}
    return artifact | overrides


def _statement_artifact(**overrides: object) -> dict[str, object]:
    artifact: dict[str, object] = {
        "toolCallId": None,
        "document_id": "doc-1",
        "document_title": "Doc One",
        "statement_index": 4,
        "name": "Lemma 4.4",
        "targets": [],
    }
    return artifact | overrides


def _rag_message(artifact: object) -> ToolMessage:
    return ToolMessage(
        content=json.dumps(_retrieval_output()),
        name="retrieve_project_context",
        tool_call_id="call-rag",
        artifact=artifact,
    )


def _statement_message(artifact: object) -> ToolMessage:
    return ToolMessage(
        content=json.dumps(_statement_output()),
        name="statement_search",
        tool_call_id="call-statement",
        artifact=artifact,
    )


def _read_file_message(artifact: object) -> ToolMessage:
    return ToolMessage(
        content=json.dumps(
            {
                "document_id": "doc-1",
                "title": "Doc One",
                "content_type": "ocr_markdown",
                "line_numbering": "1-indexed",
                "offset": 20,
                "limit": 10,
                "total_lines": 30,
                "start_line": 20,
                "end_line": 29,
                "has_more": True,
                "next_offset": 30,
                "truncated_by": "line_limit",
                "text": "00020 | Chunk preview",
            }
        ),
        name="read_file",
        tool_call_id="call-read",
        artifact=artifact,
    )


def test_statement_search_data_part_persistence() -> None:
    artifact = {
        "toolCallId": None,
        "document_id": "doc-1",
        "document_title": "Doc One",
        "statement_index": 4,
        "name": "Lemma 4.4",
        "targets": [
            {
                "kind": "statement",
                "label": "Highlight statement",
                "page_indices": [2],
                "line_regions": [],
                "pdf_regions": [],
            }
        ],
    }
    output_result = tool_output_result(
        ToolMessage(
            content=json.dumps(_statement_output()),
            name="statement_search",
            tool_call_id="call-statement",
            artifact=artifact,
        )
    )

    assert isinstance(output_result.artifact, StatementSearchSourcesArtifact)
    chunks = tool_data_chunks("call-statement", output_result)
    state = AssistantStreamState()
    state.append_reasoning_delta("before tool")
    state.start_tool_call(
        tool_call_id="call-statement",
        tool_name="statement_search",
        tool_input=canonicalize_pdf_chat_tool_input(
            tool_name="statement_search", tool_input={"query": "lemma"}
        ),
        title="Using statement search",
    )
    state.complete_tool_call(
        tool_call_id="call-statement",
        output_result=output_result,
        data_chunks=chunks,
    )
    state.finish_active_content_parts()
    state.append_reasoning_delta("after tool")
    state.append_text_delta("answer")
    state.finish_active_content_parts()
    committed = state.completed()

    assert len(chunks) == 1
    assert chunks[0].type == "data-statement-search-source"
    assert chunks[0].id == "call-statement"
    assert committed.emitted_text == "answer"
    assert _dump_parts(committed.persisted_ui_parts) == [
        {"type": "reasoning", "text": "before tool", "state": "done"},
        {"type": "step-start"},
        {
            "type": "tool-statement_search",
            "toolCallId": "call-statement",
            "state": "output-available",
            "input": {"query": "lemma"},
            "title": "Using statement search",
            "output": _statement_output(),
        },
        {
            "type": "data-statement-search-source",
            "id": "call-statement",
            "data": {
                **artifact,
                "toolCallId": "call-statement",
                "statement_type": None,
                "author_label": None,
                "system_number": None,
                "identifiers": [],
                "aliases": [],
            },
        },
        {"type": "reasoning", "text": "after tool", "state": "done"},
        {"type": "text", "text": "answer", "state": "done"},
    ]


def test_statement_search_identifier_uses_shared_projection_fields() -> None:
    output_result = tool_output_result(
        _statement_message(
            _statement_artifact(
                identifiers=[
                    {
                        "kind": "declared_alias",
                        "normalized_label": "thm:main",
                        "display_value": "Thm:Main",
                    }
                ]
            )
        )
    )

    assert isinstance(output_result.artifact, StatementSearchSourcesArtifact)
    identifier = output_result.artifact.data.identifiers[0]
    assert identifier.model_dump() == {
        "kind": "declared_alias",
        "normalized_type": None,
        "normalized_label": "thm:main",
        "display_value": "Thm:Main",
    }
    chunk = output_result.artifact.data_chunk("call-statement")
    assert chunk.model_dump(mode="json", by_alias=True)["data"]["identifiers"] == [
        identifier.model_dump()
    ]


def test_statement_search_identifier_rejects_invalid_kind() -> None:
    with pytest.raises(ChatStreamArtifactContractError, match="malformed"):
        tool_output_result(
            _statement_message(
                _statement_artifact(
                    identifiers=[
                        {
                            "kind": "latex",
                            "normalized_type": "theorem",
                            "normalized_label": "thm:main",
                            "display_value": "Thm:Main",
                        }
                    ]
                )
            )
        )


def test_statement_search_identifier_rejects_extra_fields() -> None:
    with pytest.raises(ChatStreamArtifactContractError, match="malformed"):
        tool_output_result(
            _statement_message(
                _statement_artifact(
                    identifiers=[
                        {
                            "kind": "declared_alias",
                            "normalized_type": "theorem",
                            "normalized_label": "thm:main",
                            "display_value": "Thm:Main",
                            "unexpected": True,
                        }
                    ]
                )
            )
        )


def test_rag_sources_data_part_persistence() -> None:
    artifact = {
        "toolCallId": None,
        "sources": [
            {
                "sourceId": "doc-1:chunk:chunk_001",
                "sourceRef": "chunk_001",
                "documentId": "doc-1",
                "documentRef": "D1",
                "documentTitle": "Doc One",
                "chunkId": "chunk_001",
                "citationId": "doc-1:chunk:chunk_001",
                "title": "Doc One",
                "pageIndices": [2],
                "markdownStartLine": 20,
                "markdownEndLine": 30,
                "line_regions": [{"page_index": 2, "bbox_2d": [1, 2, 3, 4]}],
                "pdf_regions": [],
                "snippet": "Chunk preview",
            }
        ],
    }
    output_result = tool_output_result(
        ToolMessage(
            content=json.dumps(_retrieval_output()),
            name="retrieve_project_context",
            tool_call_id="call-rag",
            artifact=artifact,
        )
    )

    assert isinstance(output_result.artifact, RagSourcesArtifact)
    chunks = tool_data_chunks("call-rag", output_result)
    state = AssistantStreamState()
    state.start_tool_call(
        tool_call_id="call-rag",
        tool_name="retrieve_project_context",
        tool_input=canonicalize_pdf_chat_tool_input(
            tool_name="retrieve_project_context", tool_input={"query": "context"}
        ),
        title="Retrieving context",
    )
    state.complete_tool_call(
        tool_call_id="call-rag",
        output_result=output_result,
        data_chunks=chunks,
    )
    committed = state.completed()

    assert len(chunks) == 1
    assert chunks[0].type == "data-rag-sources"
    assert chunks[0].id == "call-rag"
    assert _dump_parts(committed.persisted_ui_parts) == [
        {"type": "step-start"},
        {
            "type": "tool-retrieve_project_context",
            "toolCallId": "call-rag",
            "state": "output-available",
            "input": {"query": "context"},
            "title": "Retrieving context",
            "output": _retrieval_output(),
        },
        {
            "type": "data-rag-sources",
            "id": "call-rag",
            "data": {
                **artifact,
                "toolCallId": "call-rag",
            },
        },
    ]


def test_read_file_chunk_sources_use_rag_source_data_part() -> None:
    output_result = tool_output_result(
        _read_file_message(
            _rag_artifact(
                sources=[_rag_source(sourceRef="chunk_002", chunkId="chunk_002")]
            )
        )
    )

    assert isinstance(output_result.artifact, RagSourcesArtifact)
    chunks = tool_data_chunks("call-read", output_result)

    assert len(chunks) == 1
    assert chunks[0].type == "data-rag-sources"
    assert chunks[0].data.tool_call_id == "call-read"
    assert chunks[0].data.sources[0].source_ref == "chunk_002"


def test_non_string_tool_output_is_detached_at_message_boundary() -> None:
    message = ToolMessage(
        content=[{"id": "doc-1", "title": "Notes", "status": "fully_indexed"}],
        name="list_project_documents",
        tool_call_id="call-list",
    )
    output_result = tool_output_result(message)
    state = AssistantStreamState()
    state.start_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input=canonicalize_pdf_chat_tool_input(
            tool_name="list_project_documents", tool_input={}
        ),
        title="Listing documents",
    )
    state.complete_tool_call(
        tool_call_id="call-list",
        output_result=output_result,
        data_chunks=(),
    )

    message_content = message.content
    assert isinstance(message_content, list)
    provider_part = message_content[0]
    assert isinstance(provider_part, dict)
    provider_part["title"] = "Mutated provider value"

    output_part = state.completed().persisted_ui_parts[1]
    assert output_part.model_dump(mode="json", by_alias=True)["output"] == [
        {"id": "doc-1", "title": "Notes", "status": "fully_indexed"}
    ]


@pytest.mark.parametrize(
    ("message", "artifact_type", "tool_call_id"),
    [
        pytest.param(
            _rag_message(_rag_artifact(toolCallId="call-rag")),
            RagSourcesArtifact,
            "call-rag",
            id="rag",
        ),
        pytest.param(
            _statement_message(_statement_artifact(toolCallId="call-statement")),
            StatementSearchSourcesArtifact,
            "call-statement",
            id="statement-search",
        ),
    ],
)
def test_known_source_artifact_matching_tool_call_id_emits_stream_id(
    message: ToolMessage,
    artifact_type: type[RagSourcesArtifact | StatementSearchSourcesArtifact],
    tool_call_id: str,
) -> None:
    output_result = tool_output_result(message)

    assert isinstance(output_result.artifact, artifact_type)
    assert output_result.artifact.tool_call_id == tool_call_id
    chunks = tool_data_chunks(tool_call_id, output_result)

    assert len(chunks) == 1
    assert chunks[0].id == tool_call_id
    assert chunks[0].data.tool_call_id == tool_call_id


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(
            _rag_message(_rag_artifact(sources=[_rag_source(pageIndices=[True])])),
            id="rag-page-indices",
        ),
        pytest.param(
            _rag_message(_rag_artifact(sources=[_rag_source(markdownStartLine=False)])),
            id="rag-markdown-start-line",
        ),
        pytest.param(
            _rag_message(_rag_artifact(sources=[_rag_source(markdownEndLine="30")])),
            id="rag-markdown-end-line",
        ),
        pytest.param(
            _statement_message(_statement_artifact(statement_index=True)),
            id="statement-index",
        ),
        pytest.param(
            _statement_message(
                _statement_artifact(targets=[_statement_target(page_indices=["2"])])
            ),
            id="statement-page-indices",
        ),
    ],
)
def test_known_source_artifact_rejects_numeric_coercion(
    message: ToolMessage,
) -> None:
    with pytest.raises(ChatStreamArtifactContractError):
        tool_output_result(message)


def test_rag_sources_artifact_rejects_page_indices_field_name() -> None:
    source = {
        "sourceId": "doc-1:chunk:chunk_001",
        "sourceRef": "chunk_001",
        "documentId": "doc-1",
        "documentRef": "D1",
        "documentTitle": "Doc One",
        "chunkId": "chunk_001",
        "citationId": "doc-1:chunk:chunk_001",
        "title": "Doc One",
        "page_indices": [2],
        "markdownStartLine": 20,
        "markdownEndLine": 30,
        "line_regions": [],
        "pdf_regions": [],
        "snippet": "Chunk preview",
    }

    with pytest.raises(ChatStreamArtifactContractError, match="malformed"):
        tool_output_result(
            ToolMessage(
                content='[{"chunk_id":"chunk_001","statements":[]}]',
                name="retrieve_project_context",
                tool_call_id="call-rag",
                artifact={"toolCallId": None, "sources": [source]},
            )
        )


@pytest.mark.parametrize(
    ("message", "error_match"),
    [
        pytest.param(
            _rag_message(_rag_artifact(sources="bad")),
            "artifact.sources must be a list",
            id="rag",
        ),
        pytest.param(
            _statement_message(_statement_artifact(targets="bad")),
            "artifact.targets must be a list",
            id="statement-search",
        ),
    ],
)
def test_known_source_artifact_rejects_non_list_collection(
    message: ToolMessage,
    error_match: str,
) -> None:
    with pytest.raises(ChatStreamArtifactContractError, match=error_match):
        tool_output_result(message)


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(
            _rag_message(_rag_artifact(toolCallId=object())),
            id="rag",
        ),
        pytest.param(
            _statement_message(_statement_artifact(toolCallId=object())),
            id="statement-search",
        ),
    ],
)
def test_known_source_artifact_rejects_invalid_tool_call_id(
    message: ToolMessage,
) -> None:
    with pytest.raises(
        ChatStreamArtifactContractError,
        match="artifact.toolCallId must be a string or null",
    ):
        tool_output_result(message)


@pytest.mark.parametrize(
    ("message", "error_match"),
    [
        pytest.param(
            _rag_message(_rag_artifact(extra=True)),
            "unexpected fields",
            id="rag-extra",
        ),
        pytest.param(
            _rag_message({"toolCallId": None}),
            "missing required",
            id="rag-missing",
        ),
        pytest.param(
            _statement_message(_statement_artifact(extra=True)),
            "unexpected fields",
            id="statement-search-extra",
        ),
        pytest.param(
            _statement_message(
                {
                    key: value
                    for key, value in _statement_artifact().items()
                    if key != "targets"
                }
            ),
            "missing required",
            id="statement-search-missing",
        ),
    ],
)
def test_known_source_artifact_rejects_missing_and_extra_keys(
    message: ToolMessage,
    error_match: str,
) -> None:
    with pytest.raises(ChatStreamArtifactContractError, match=error_match):
        tool_output_result(message)


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(
            _rag_message(
                _rag_artifact(
                    sources=[
                        _rag_source(
                            line_regions=[
                                {
                                    "page_index": True,
                                    "bbox_2d": [1, 2, 3, 4],
                                }
                            ]
                        )
                    ]
                )
            ),
            id="rag",
        ),
        pytest.param(
            _statement_message(
                _statement_artifact(
                    targets=[
                        _statement_target(
                            line_regions=[
                                {
                                    "page_index": True,
                                    "bbox_2d": [1, 2, 3, 4],
                                }
                            ]
                        )
                    ]
                )
            ),
            id="statement-search",
        ),
    ],
)
def test_known_source_artifact_rejects_malformed_region_data(
    message: ToolMessage,
) -> None:
    with pytest.raises(ChatStreamArtifactContractError, match="malformed"):
        tool_output_result(message)


def test_error_tool_output_has_no_data_chunks() -> None:
    output_result = ToolOutputResult(
        status="error",
        output="bad",
        tool_name="read_file",
        error_text="bad",
        artifact={"targets": [], "sources": []},
    )

    assert tool_data_chunks("call-error", output_result) == ()


def test_known_tool_error_output_with_malformed_artifact_has_no_data_chunks() -> None:
    output_result = tool_output_result(
        ToolMessage(
            content="bad",
            name="statement_search",
            tool_call_id="call-error",
            status="error",
            artifact={"targets": "not-a-list"},
        )
    )

    assert output_result.status == "error"
    assert tool_data_chunks("call-error", output_result) == ()


def test_ambiguous_success_statement_search_artifact_raises() -> None:
    with pytest.raises(ChatStreamArtifactContractError):
        tool_output_result(
            ToolMessage(
                content='{"ok":true}',
                name="statement_search",
                tool_call_id="call-mixed",
                artifact={"targets": [], "sources": []},
            )
        )


def test_malformed_statement_selector_raises() -> None:
    artifact = {
        "toolCallId": None,
        "document_id": "doc-1",
        "statement_index": 4,
        "name": "Lemma 4.4",
        "targets": [
            {
                "kind": "statement",
                "label": "Highlight statement",
                "page_indices": [2],
                "line_regions": [],
                "pdf_regions": [],
            }
        ],
    }

    with pytest.raises(ChatStreamArtifactContractError):
        tool_output_result(
            ToolMessage(
                content='{"name":"Lemma 4.4","references":[],"used_by":[]}',
                name="statement_search",
                tool_call_id="call-malformed",
                artifact=artifact,
            )
        )


def test_non_dict_known_tool_message_artifact_raises() -> None:
    with pytest.raises(ChatStreamArtifactContractError):
        tool_output_result(
            ToolMessage(
                content="ok",
                name="statement_search",
                tool_call_id="call-bad-artifact",
                artifact=["bad"],
            )
        )


def test_statement_search_no_match_allows_null_output_and_artifact() -> None:
    output_result = tool_output_result(
        ToolMessage(
            content="null",
            name="statement_search",
            tool_call_id="call-no-match",
            artifact=None,
        )
    )

    assert output_result.status == "success"
    assert output_result.output is None
    assert output_result.artifact is None
    assert tool_data_chunks("call-no-match", output_result) == ()


@pytest.mark.parametrize(
    ("tool_call_id", "output_result", "error_match"),
    [
        pytest.param(
            "call-rag",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="retrieve_project_context",
                artifact=None,
            ),
            "parsed RAG",
            id="rag-missing",
        ),
        pytest.param(
            "call-rag",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="retrieve_project_context",
                artifact={"toolCallId": None, "sources": []},
            ),
            "parsed RAG",
            id="rag-unparsed",
        ),
        pytest.param(
            "call-rag",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="retrieve_project_context",
                artifact=StatementSearchSourcesArtifact.from_artifact(
                    _statement_artifact()
                ),
            ),
            "parsed RAG",
            id="rag-wrong-artifact-type",
        ),
        pytest.param(
            "call-statement",
            ToolOutputResult(
                status="success",
                output={"name": "Lemma 4.4"},
                tool_name="statement_search",
                artifact=None,
            ),
            "parsed statement-search",
            id="statement-search-missing",
        ),
        pytest.param(
            "call-statement",
            ToolOutputResult(
                status="success",
                output={"name": "Lemma 4.4"},
                tool_name="statement_search",
                artifact=_statement_artifact(),
            ),
            "parsed statement-search",
            id="statement-search-unparsed",
        ),
        pytest.param(
            "call-statement",
            ToolOutputResult(
                status="success",
                output={"name": "Lemma 4.4"},
                tool_name="statement_search",
                artifact=RagSourcesArtifact.from_artifact(
                    _rag_artifact(), tool_name="retrieve_project_context"
                ),
            ),
            "parsed statement-search",
            id="statement-search-wrong-artifact-type",
        ),
    ],
)
def test_successful_known_source_output_requires_parsed_artifact_for_data_chunks(
    tool_call_id: str,
    output_result: ToolOutputResult,
    error_match: str,
) -> None:
    with pytest.raises(ChatStreamArtifactContractError, match=error_match):
        tool_data_chunks(tool_call_id, output_result)
