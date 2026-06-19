from __future__ import annotations

from langchain_core.messages import ToolMessage

from app.chat.streaming.tool_parts import (
    PersistedUiParts,
    ToolOutputResult,
    tool_data_chunks,
    tool_output_result,
)


def test_persisted_ui_parts_adds_tool_input_part() -> None:
    persisted = PersistedUiParts()

    persisted.add_tool_input(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input={"limit": 5},
        title="Listing documents",
    )

    assert persisted.parts == [
        {"type": "step-start"},
        {
            "type": "tool-list_project_documents",
            "toolCallId": "call-list",
            "state": "input-available",
            "input": {"limit": 5},
            "title": "Listing documents",
        },
    ]
    assert persisted.tool_part_indexes == {"call-list": 1}


def test_persisted_ui_parts_applies_successful_tool_output() -> None:
    persisted = PersistedUiParts()
    persisted.add_tool_input(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input={},
        title="Listing documents",
    )

    persisted.apply_tool_output(
        "call-list",
        ToolOutputResult(status="success", output=[]),
    )

    assert persisted.parts[1] == {
        "type": "tool-list_project_documents",
        "toolCallId": "call-list",
        "state": "output-available",
        "input": {},
        "title": "Listing documents",
        "output": [],
    }


def test_persisted_ui_parts_applies_error_tool_output() -> None:
    persisted = PersistedUiParts(
        parts=[
            {"type": "step-start"},
            {
                "type": "tool-read_file",
                "toolCallId": "call-read",
                "state": "output-available",
                "input": {"document_id": "doc-1"},
                "title": "Reading PDF markdown",
                "output": "old output",
            },
        ],
        tool_part_indexes={"call-read": 1},
    )

    persisted.apply_tool_output(
        "call-read",
        ToolOutputResult(
            status="error",
            output="Document OCR unavailable",
            error_text="Document OCR unavailable",
        ),
    )

    assert persisted.parts[1] == {
        "type": "tool-read_file",
        "toolCallId": "call-read",
        "state": "output-error",
        "input": {"document_id": "doc-1"},
        "title": "Reading PDF markdown",
        "errorText": "Document OCR unavailable",
    }


def test_persisted_ui_parts_stale_tool_index_does_not_mutate_wrong_part() -> None:
    persisted = PersistedUiParts(
        parts=[{"type": "step-start"}],
        tool_part_indexes={"call-list": 99},
    )

    persisted.apply_tool_output(
        "call-list",
        ToolOutputResult(status="success", output=[]),
    )
    persisted.apply_tool_output(
        "missing-call",
        ToolOutputResult(status="error", output="bad", error_text="bad"),
    )

    assert persisted.parts == [{"type": "step-start"}]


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

    chunks = tool_data_chunks("call-statement", output_result)
    persisted = PersistedUiParts()
    persisted.add_data_chunk(chunks[0])

    assert len(chunks) == 1
    assert chunks[0].type == "data-statement-search-source"
    assert chunks[0].id == "call-statement"
    assert persisted.parts == [
        {
            "type": "data-statement-search-source",
            "id": "call-statement",
            "data": {
                **artifact,
                "toolCallId": "call-statement",
            },
        }
    ]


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

    chunks = tool_data_chunks("call-rag", output_result)
    persisted = PersistedUiParts()
    persisted.add_data_chunk(chunks[0])

    assert len(chunks) == 1
    assert chunks[0].type == "data-rag-sources"
    assert chunks[0].id == "call-rag"
    assert persisted.parts == [
        {
            "type": "data-rag-sources",
            "id": "call-rag",
            "data": {
                **artifact,
                "toolCallId": "call-rag",
            },
        }
    ]


def test_error_tool_output_has_no_data_chunks() -> None:
    output_result = ToolOutputResult(
        status="error",
        output="bad",
        error_text="bad",
        artifact={"targets": [], "sources": []},
    )

    assert tool_data_chunks("call-error", output_result) == ()


def test_ambiguous_success_tool_artifact_emits_no_data_chunks() -> None:
    output_result = ToolOutputResult(
        status="success",
        output="ok",
        artifact={"targets": [], "sources": []},
    )

    assert tool_data_chunks("call-mixed", output_result) == ()


def test_malformed_statement_selector_emits_no_data_chunks() -> None:
    output_result = ToolOutputResult(
        status="success",
        output="ok",
        artifact={"targets": "not-a-list"},
    )

    assert tool_data_chunks("call-malformed", output_result) == ()


def test_non_dict_tool_message_artifact_is_ignored() -> None:
    output_result = tool_output_result(
        ToolMessage(
            content="ok",
            name="statement_search",
            tool_call_id="call-bad-artifact",
            artifact=["bad"],
        )
    )

    assert output_result.artifact is None
