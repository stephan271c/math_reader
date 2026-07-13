from __future__ import annotations

import pytest
from langchain_core.messages import ToolMessage

from app.chat.streaming.mapper import AssistantStreamState
from app.chat.streaming.tool_parts import (
    ChatStreamArtifactContractError,
    RagSourcesArtifact,
    StatementSearchSourcesArtifact,
    ToolOutputResult,
    tool_data_chunks,
    tool_output_result,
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
            content='{"name":"Lemma 4.4","references":[],"used_by":[]}',
            name="statement_search",
            tool_call_id="call-statement",
            artifact=artifact,
        )
    )

    assert isinstance(output_result.artifact, StatementSearchSourcesArtifact)
    chunks = tool_data_chunks("call-statement", output_result)
    state = AssistantStreamState()
    state.start_tool_call(
        tool_call_id="call-statement",
        tool_name="statement_search",
        tool_input={"query": "lemma"},
        title="Using statement search",
    )
    state.complete_tool_call(
        tool_call_id="call-statement",
        output_result=output_result,
        data_chunks=chunks,
    )
    committed = state.completed()

    assert len(chunks) == 1
    assert chunks[0].type == "data-statement-search-source"
    assert chunks[0].id == "call-statement"
    assert committed.detached_ui_parts() == [
        {"type": "step-start"},
        {
            "type": "tool-statement_search",
            "toolCallId": "call-statement",
            "state": "output-available",
            "input": {"query": "lemma"},
            "title": "Using statement search",
            "output": {
                "name": "Lemma 4.4",
                "references": [],
                "used_by": [],
            },
        },
        {
            "type": "data-statement-search-source",
            "id": "call-statement",
            "data": {
                **artifact,
                "toolCallId": "call-statement",
            },
        },
    ]


def test_statement_search_artifact_matching_tool_call_id_emits_stream_id() -> None:
    artifact = {
        "toolCallId": "call-statement",
        "document_id": "doc-1",
        "document_title": "Doc One",
        "statement_index": 4,
        "name": "Lemma 4.4",
        "targets": [],
    }
    output_result = tool_output_result(
        ToolMessage(
            content='{"name":"Lemma 4.4","references":[],"used_by":[]}',
            name="statement_search",
            tool_call_id="call-statement",
            artifact=artifact,
        )
    )

    assert isinstance(output_result.artifact, StatementSearchSourcesArtifact)
    assert output_result.artifact.tool_call_id == "call-statement"
    chunks = tool_data_chunks("call-statement", output_result)

    assert len(chunks) == 1
    assert chunks[0].id == "call-statement"
    assert chunks[0].data.tool_call_id == "call-statement"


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
            content='[{"chunk_id":"chunk_001","statements":[]}]',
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
        tool_input={"query": "context"},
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
    assert committed.detached_ui_parts() == [
        {"type": "step-start"},
        {
            "type": "tool-retrieve_project_context",
            "toolCallId": "call-rag",
            "state": "output-available",
            "input": {"query": "context"},
            "title": "Retrieving context",
            "output": [{"chunk_id": "chunk_001", "statements": []}],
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


def test_rag_sources_artifact_matching_tool_call_id_emits_stream_id() -> None:
    output_result = tool_output_result(
        ToolMessage(
            content='[{"chunk_id":"chunk_001","statements":[]}]',
            name="retrieve_project_context",
            tool_call_id="call-rag",
            artifact={"toolCallId": "call-rag", "sources": []},
        )
    )

    assert isinstance(output_result.artifact, RagSourcesArtifact)
    assert output_result.artifact.tool_call_id == "call-rag"
    chunks = tool_data_chunks("call-rag", output_result)

    assert len(chunks) == 1
    assert chunks[0].id == "call-rag"
    assert chunks[0].data.tool_call_id == "call-rag"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pageIndices", [True]),
        ("markdownStartLine", False),
        ("markdownEndLine", "30"),
    ],
)
def test_rag_sources_artifact_rejects_numeric_coercion(
    field: str,
    value: object,
) -> None:
    source = {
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
    source[field] = value

    with pytest.raises(ChatStreamArtifactContractError):
        tool_output_result(
            ToolMessage(
                content='[{"chunk_id":"chunk_001","statements":[]}]',
                name="retrieve_project_context",
                tool_call_id="call-rag",
                artifact={"toolCallId": None, "sources": [source]},
            )
        )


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


def test_rag_sources_artifact_rejects_non_list_sources() -> None:
    with pytest.raises(
        ChatStreamArtifactContractError,
        match="artifact.sources must be a list",
    ):
        tool_output_result(
            ToolMessage(
                content='[{"chunk_id":"chunk_001","statements":[]}]',
                name="retrieve_project_context",
                tool_call_id="call-rag",
                artifact={"toolCallId": None, "sources": "bad"},
            )
        )


def test_rag_sources_artifact_rejects_invalid_tool_call_id() -> None:
    with pytest.raises(
        ChatStreamArtifactContractError,
        match="artifact.toolCallId must be a string or null",
    ):
        tool_output_result(
            ToolMessage(
                content='[{"chunk_id":"chunk_001","statements":[]}]',
                name="retrieve_project_context",
                tool_call_id="call-rag",
                artifact={"toolCallId": object(), "sources": []},
            )
        )


def test_rag_sources_artifact_rejects_missing_and_extra_keys() -> None:
    with pytest.raises(ChatStreamArtifactContractError, match="unexpected fields"):
        tool_output_result(
            ToolMessage(
                content='[{"chunk_id":"chunk_001","statements":[]}]',
                name="retrieve_project_context",
                tool_call_id="call-rag",
                artifact={"toolCallId": None, "sources": [], "extra": True},
            )
        )

    with pytest.raises(ChatStreamArtifactContractError, match="missing required"):
        tool_output_result(
            ToolMessage(
                content='[{"chunk_id":"chunk_001","statements":[]}]',
                name="retrieve_project_context",
                tool_call_id="call-rag",
                artifact={"toolCallId": None},
            )
        )


def test_rag_sources_artifact_rejects_malformed_region_data() -> None:
    source = {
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
        "line_regions": [{"page_index": True, "bbox_2d": [1, 2, 3, 4]}],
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
    ("field", "value"),
    [
        ("statement_index", True),
        ("page_indices", ["2"]),
    ],
)
def test_statement_search_artifact_rejects_numeric_coercion(
    field: str,
    value: object,
) -> None:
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
    if field == "statement_index":
        artifact[field] = value
    else:
        artifact["targets"][0][field] = value

    with pytest.raises(ChatStreamArtifactContractError):
        tool_output_result(
            ToolMessage(
                content='{"name":"Lemma 4.4","references":[],"used_by":[]}',
                name="statement_search",
                tool_call_id="call-statement",
                artifact=artifact,
            )
        )


def test_statement_search_artifact_rejects_non_list_targets() -> None:
    with pytest.raises(
        ChatStreamArtifactContractError,
        match="artifact.targets must be a list",
    ):
        tool_output_result(
            ToolMessage(
                content='{"name":"Lemma 4.4","references":[],"used_by":[]}',
                name="statement_search",
                tool_call_id="call-statement",
                artifact={
                    "toolCallId": None,
                    "document_id": "doc-1",
                    "document_title": "Doc One",
                    "statement_index": 4,
                    "name": "Lemma 4.4",
                    "targets": "bad",
                },
            )
        )


def test_statement_search_artifact_rejects_invalid_tool_call_id() -> None:
    with pytest.raises(
        ChatStreamArtifactContractError,
        match="artifact.toolCallId must be a string or null",
    ):
        tool_output_result(
            ToolMessage(
                content='{"name":"Lemma 4.4","references":[],"used_by":[]}',
                name="statement_search",
                tool_call_id="call-statement",
                artifact={
                    "toolCallId": object(),
                    "document_id": "doc-1",
                    "document_title": "Doc One",
                    "statement_index": 4,
                    "name": "Lemma 4.4",
                    "targets": [],
                },
            )
        )


def test_statement_search_artifact_rejects_missing_and_extra_keys() -> None:
    artifact = {
        "toolCallId": None,
        "document_id": "doc-1",
        "document_title": "Doc One",
        "statement_index": 4,
        "name": "Lemma 4.4",
        "targets": [],
    }

    with pytest.raises(ChatStreamArtifactContractError, match="unexpected fields"):
        tool_output_result(
            ToolMessage(
                content='{"name":"Lemma 4.4","references":[],"used_by":[]}',
                name="statement_search",
                tool_call_id="call-statement",
                artifact={**artifact, "extra": True},
            )
        )

    missing_targets = {
        key: value for key, value in artifact.items() if key != "targets"
    }
    with pytest.raises(ChatStreamArtifactContractError, match="missing required"):
        tool_output_result(
            ToolMessage(
                content='{"name":"Lemma 4.4","references":[],"used_by":[]}',
                name="statement_search",
                tool_call_id="call-statement",
                artifact=missing_targets,
            )
        )


def test_statement_search_artifact_rejects_malformed_region_data() -> None:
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
                "line_regions": [{"page_index": True, "bbox_2d": [1, 2, 3, 4]}],
                "pdf_regions": [],
            }
        ],
    }

    with pytest.raises(ChatStreamArtifactContractError, match="malformed"):
        tool_output_result(
            ToolMessage(
                content='{"name":"Lemma 4.4","references":[],"used_by":[]}',
                name="statement_search",
                tool_call_id="call-statement",
                artifact=artifact,
            )
        )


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


def test_successful_rag_output_requires_parsed_artifact_for_data_chunks() -> None:
    with pytest.raises(ChatStreamArtifactContractError, match="parsed RAG"):
        tool_data_chunks(
            "call-rag",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="retrieve_project_context",
                artifact=None,
            ),
        )

    with pytest.raises(ChatStreamArtifactContractError, match="parsed RAG"):
        tool_data_chunks(
            "call-rag",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="retrieve_project_context",
                artifact={"toolCallId": None, "sources": []},
            ),
        )

    with pytest.raises(ChatStreamArtifactContractError, match="parsed RAG"):
        tool_data_chunks(
            "call-rag",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="retrieve_project_context",
                artifact=StatementSearchSourcesArtifact(
                    tool_call_id=None,
                    document_id="doc-1",
                    document_title="Doc One",
                    statement_index=4,
                    name="Lemma 4.4",
                    targets=(),
                ),
            ),
        )


def test_successful_statement_search_output_requires_parsed_artifact_for_data_chunks() -> (
    None
):
    with pytest.raises(
        ChatStreamArtifactContractError, match="parsed statement-search"
    ):
        tool_data_chunks(
            "call-statement",
            ToolOutputResult(
                status="success",
                output={"name": "Lemma 4.4"},
                tool_name="statement_search",
                artifact=None,
            ),
        )

    with pytest.raises(
        ChatStreamArtifactContractError, match="parsed statement-search"
    ):
        tool_data_chunks(
            "call-statement",
            ToolOutputResult(
                status="success",
                output={"name": "Lemma 4.4"},
                tool_name="statement_search",
                artifact={
                    "toolCallId": None,
                    "document_id": "doc-1",
                    "document_title": "Doc One",
                    "statement_index": 4,
                    "name": "Lemma 4.4",
                    "targets": [],
                },
            ),
        )

    with pytest.raises(
        ChatStreamArtifactContractError, match="parsed statement-search"
    ):
        tool_data_chunks(
            "call-statement",
            ToolOutputResult(
                status="success",
                output={"name": "Lemma 4.4"},
                tool_name="statement_search",
                artifact=RagSourcesArtifact(tool_call_id=None, sources=()),
            ),
        )
