from __future__ import annotations

import pytest
from langchain_core.messages import ToolMessage

from app.chat.streaming.tool_parts import (
    ChatStreamArtifactContractError,
    RagSourcesArtifact,
    StatementSearchSourcesArtifact,
    ToolOutputResult,
    ToolStepLedger,
    tool_data_chunks,
    tool_output_result,
)


def test_tool_step_ledger_adds_tool_input_part() -> None:
    ledger = ToolStepLedger()

    started = ledger.start_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input={"limit": 5},
        title="Listing documents",
    )

    assert started is True
    assert ledger.parts == [
        {"type": "step-start"},
        {
            "type": "tool-list_project_documents",
            "toolCallId": "call-list",
            "state": "input-available",
            "input": {"limit": 5},
            "title": "Listing documents",
        },
    ]


def test_tool_step_ledger_applies_successful_tool_output() -> None:
    ledger = ToolStepLedger()
    ledger.start_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input={},
        title="Listing documents",
    )

    completed = ledger.complete_tool_call(
        "call-list",
        ToolOutputResult(
            status="success",
            output=[],
            tool_name="list_project_documents",
        ),
    )

    assert completed is True
    assert ledger.parts[1] == {
        "type": "tool-list_project_documents",
        "toolCallId": "call-list",
        "state": "output-available",
        "input": {},
        "title": "Listing documents",
        "output": [],
    }


def test_tool_step_ledger_applies_error_tool_output() -> None:
    ledger = ToolStepLedger()
    ledger.start_tool_call(
        tool_call_id="call-read",
        tool_name="read_file",
        tool_input={"document_id": "doc-1"},
        title="Reading PDF markdown",
    )
    ledger.complete_tool_call(
        "call-read",
        ToolOutputResult(
            status="success",
            output="old output",
            tool_name="read_file",
        ),
    )
    ledger._completed_call_ids.clear()

    ledger.complete_tool_call(
        "call-read",
        ToolOutputResult(
            status="error",
            output="Document OCR unavailable",
            tool_name="read_file",
            error_text="Document OCR unavailable",
        ),
    )

    assert ledger.parts[1] == {
        "type": "tool-read_file",
        "toolCallId": "call-read",
        "state": "output-error",
        "input": {"document_id": "doc-1"},
        "title": "Reading PDF markdown",
        "errorText": "Document OCR unavailable",
    }


def test_tool_step_ledger_missing_tool_call_id_raises() -> None:
    ledger = ToolStepLedger()

    with pytest.raises(ChatStreamArtifactContractError):
        ledger.complete_tool_call(
            "missing-call",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="list_project_documents",
            ),
        )


def test_tool_step_ledger_out_of_range_tool_index_raises() -> None:
    ledger = ToolStepLedger(
        parts=[{"type": "step-start"}],
        _steps={"call-list": object()},
        _part_indexes_by_call_id={"call-list": 99},
    )

    with pytest.raises(ChatStreamArtifactContractError):
        ledger.complete_tool_call(
            "call-list",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="list_project_documents",
            ),
        )


def test_tool_step_ledger_non_tool_part_index_raises() -> None:
    ledger = ToolStepLedger(
        parts=[{"type": "step-start"}],
        _steps={"call-list": object()},
        _part_indexes_by_call_id={"call-list": 0},
    )

    with pytest.raises(ChatStreamArtifactContractError):
        ledger.complete_tool_call(
            "call-list",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="list_project_documents",
            ),
        )


def test_tool_step_ledger_wrong_type_with_matching_tool_call_id_raises() -> None:
    ledger = ToolStepLedger(
        parts=[
            {
                "type": "data-rag-sources",
                "id": "call-list",
                "toolCallId": "call-list",
                "data": {},
            }
        ],
        _steps={"call-list": object()},
        _part_indexes_by_call_id={"call-list": 0},
    )

    with pytest.raises(
        ChatStreamArtifactContractError,
        match="call-list.*data-rag-sources",
    ):
        ledger.complete_tool_call(
            "call-list",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="list_project_documents",
            ),
        )


def test_tool_step_ledger_wrong_tool_part_type_with_matching_tool_call_id_raises() -> (
    None
):
    persisted_part = {
        "type": "tool-read_file",
        "toolCallId": "call-list",
        "state": "output-available",
        "input": {"document_id": "doc-1"},
        "title": "Reading PDF markdown",
        "output": "old output",
    }
    ledger = ToolStepLedger(
        parts=[persisted_part.copy()],
        _steps={"call-list": object()},
        _part_indexes_by_call_id={"call-list": 0},
    )

    with pytest.raises(ChatStreamArtifactContractError) as exc_info:
        ledger.complete_tool_call(
            "call-list",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="list_project_documents",
            ),
        )

    error = str(exc_info.value)
    assert "call-list" in error
    assert "tool-list_project_documents" in error
    assert "tool-read_file" in error
    assert ledger.parts[0] == persisted_part


def test_tool_step_ledger_stream_tool_chunk_with_matching_tool_call_id_raises() -> None:
    ledger = ToolStepLedger(
        parts=[
            {
                "type": "tool-input-available",
                "toolCallId": "call-list",
                "toolName": "list_project_documents",
                "input": {},
                "title": "Listing documents",
            }
        ],
        _steps={"call-list": object()},
        _part_indexes_by_call_id={"call-list": 0},
    )

    with pytest.raises(
        ChatStreamArtifactContractError,
        match="call-list.*tool-input-available",
    ):
        ledger.complete_tool_call(
            "call-list",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="list_project_documents",
            ),
        )


def test_tool_step_ledger_mismatched_tool_call_id_raises() -> None:
    ledger = ToolStepLedger(
        parts=[
            {
                "type": "tool-list_project_documents",
                "toolCallId": "other-call",
                "state": "input-available",
                "input": {},
                "title": "Listing documents",
            }
        ],
        _steps={"call-list": object()},
        _part_indexes_by_call_id={"call-list": 0},
    )

    with pytest.raises(ChatStreamArtifactContractError):
        ledger.complete_tool_call(
            "call-list",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="list_project_documents",
            ),
        )


def test_tool_step_ledger_empty_tool_output_name_raises() -> None:
    ledger = ToolStepLedger()
    ledger.start_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input={},
        title="Listing documents",
    )

    with pytest.raises(
        ChatStreamArtifactContractError,
        match="Tool output for 'call-list' tool name must be a non-empty string",
    ):
        ledger.complete_tool_call(
            "call-list",
            ToolOutputResult(status="success", output=[], tool_name=""),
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
    ledger = ToolStepLedger()
    ledger.add_data_chunk(chunks[0])

    assert len(chunks) == 1
    assert chunks[0].type == "data-statement-search-source"
    assert chunks[0].id == "call-statement"
    assert ledger.parts == [
        {
            "type": "data-statement-search-source",
            "id": "call-statement",
            "data": {
                **artifact,
                "toolCallId": "call-statement",
            },
        }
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


def test_statement_search_artifact_mismatched_tool_call_id_raises() -> None:
    output_result = tool_output_result(
        ToolMessage(
            content='{"name":"Lemma 4.4","references":[],"used_by":[]}',
            name="statement_search",
            tool_call_id="call-statement",
            artifact={
                "toolCallId": "other-call",
                "document_id": "doc-1",
                "document_title": "Doc One",
                "statement_index": 4,
                "name": "Lemma 4.4",
                "targets": [],
            },
        )
    )

    with pytest.raises(ChatStreamArtifactContractError, match="does not match"):
        tool_data_chunks("call-statement", output_result)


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
    ledger = ToolStepLedger()
    ledger.add_data_chunk(chunks[0])

    assert len(chunks) == 1
    assert chunks[0].type == "data-rag-sources"
    assert chunks[0].id == "call-rag"
    assert ledger.parts == [
        {
            "type": "data-rag-sources",
            "id": "call-rag",
            "data": {
                **artifact,
                "toolCallId": "call-rag",
            },
        }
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


def test_rag_sources_artifact_mismatched_tool_call_id_raises() -> None:
    output_result = tool_output_result(
        ToolMessage(
            content='[{"chunk_id":"chunk_001","statements":[]}]',
            name="retrieve_project_context",
            tool_call_id="call-rag",
            artifact={"toolCallId": "other-call", "sources": []},
        )
    )

    with pytest.raises(ChatStreamArtifactContractError, match="does not match"):
        tool_data_chunks("call-rag", output_result)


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


def test_tool_output_result_rejects_missing_tool_message_name() -> None:
    with pytest.raises(
        ChatStreamArtifactContractError,
        match="Tool message for 'call-list' tool name must be a non-empty string",
    ):
        tool_output_result(ToolMessage(content="[]", tool_call_id="call-list"))


def test_tool_output_result_rejects_empty_tool_message_name() -> None:
    with pytest.raises(
        ChatStreamArtifactContractError,
        match="Tool message for 'call-list' tool name must be a non-empty string",
    ):
        tool_output_result(ToolMessage(content="[]", name="", tool_call_id="call-list"))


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
