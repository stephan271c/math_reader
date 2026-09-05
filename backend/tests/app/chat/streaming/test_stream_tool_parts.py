from __future__ import annotations

import json

import pytest
from langchain_core.messages import ToolMessage

from app.chat.assistant_payloads import (
    AssistantReadSourceOutput,
    AssistantNoToolInput,
    AssistantProjectDocumentsResult,
    AssistantReadSourceInput,
    AssistantRetrievalResult,
    AssistantStatementSearchResult,
)
from app.chat.streaming.protocol import encode_ui_sse_chunk
from app.chat.streaming.tool_parts import (
    ChatStreamArtifactContractError,
    ToolOutputResult,
    ToolStepLedger,
    stream_tool_output_chunk,
    tool_output_result,
    tool_step_title,
)


def _statement_output(*, current: bool) -> dict[str, object]:
    legacy: dict[str, object] = {
        "document_id": "doc-1",
        "document_title": "Paper",
        "name": "Lemma 4.4",
        "statement": "A lemma.",
        "proof": None,
        "markdown_location": {
            "start_line": 20,
            "end_line": 22,
            "start_offset": None,
            "end_offset": None,
        },
        "proof_markdown_location": {
            "start_line": None,
            "end_line": None,
            "start_offset": None,
            "end_offset": None,
        },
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
    if not current:
        return legacy
    return {
        "matches": [
            {
                "source": "project",
                "reference": "Paper.pdf",
                "name": "Lemma 4.4",
                "statement": "A lemma.",
                "proof": None,
                "references": [],
                "used_by": [],
                "source_ref": "doc-1:statement:4",
            }
        ]
    }


def _statement_artifact() -> dict[str, object]:
    location = {
        "start_line": None,
        "end_line": None,
        "start_offset": 20,
        "end_offset": 22,
    }
    return {
        "sources": [
            {
                "citationId": "doc-1:statement:4",
                "sourceRef": "doc-1:statement:4",
                "documentId": "doc-1",
                "title": "Paper",
                "statementIndex": 4,
                "name": "Lemma 4.4",
                "rank": 1,
                "markdownLocation": location,
                "proofMarkdownLocation": {
                    **location,
                    "start_offset": None,
                    "end_offset": None,
                },
                "nameResolution": {
                    "method": "exact",
                    "type_match_method": None,
                    "ambiguous": False,
                    "candidate_count": 1,
                },
                "target": None,
            }
        ]
    }


def _retrieval_output(*, current: bool) -> dict[str, object]:
    location = {
        "start_line": 20,
        "end_line": 22,
        "start_offset": None,
        "end_offset": None,
    }
    statement: dict[str, object]
    if current:
        statement = {"name": "Theorem 1", "references": [], "used_by": []}
    else:
        statement = {
            "name": "Theorem 1",
            "proof": None,
            "statement": "Historical full statement",
            "author_label": "1",
            "system_number": "1",
            "used_by_names": [],
            "statement_type": "Theorem",
            "reference_names": [],
            "markdown_location": {"start_line": 20, "end_line": 22},
            "proof_markdown_location": location,
        }
    return {
        "source": "project",
        "reference": "Paper.pdf",
        "document_id": "doc-1",
        "document_title": "Paper",
        "source_ref": "chunk-1",
        "text": "Retrieved text",
        "statements": [statement],
        "additional_statement_parts": [],
    }


def test_tool_step_ledger_tracks_each_tool_lifecycle_once() -> None:
    ledger = ToolStepLedger()

    assert ledger.owns_tool_call("call-list") is False
    started = ledger.start_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input=AssistantNoToolInput(),
    )
    duplicate = ledger.start_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input=AssistantNoToolInput(),
    )
    completed = ledger.complete_tool_call(
        "call-list",
        ToolOutputResult(
            status="success",
            output=AssistantProjectDocumentsResult(documents=(), truncated=False),
            tool_name="list_project_documents",
        ),
    )
    repeated_completion = ledger.complete_tool_call(
        "call-list",
        ToolOutputResult(
            status="success",
            output=AssistantProjectDocumentsResult(documents=(), truncated=False),
            tool_name="list_project_documents",
        ),
    )

    assert completed is True
    assert started is True
    assert duplicate is False
    assert repeated_completion is False
    assert ledger.owns_tool_call("call-list") is True
    assert ledger.is_completed("call-list") is True


def test_tool_step_ledger_missing_tool_call_id_raises() -> None:
    ledger = ToolStepLedger()

    with pytest.raises(ChatStreamArtifactContractError):
        ledger.complete_tool_call(
            "missing-call",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="read_source",
            ),
        )


def test_tool_step_ledger_rejects_output_for_different_registered_tool() -> None:
    ledger = ToolStepLedger()
    ledger.start_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input=AssistantNoToolInput(),
    )

    with pytest.raises(ChatStreamArtifactContractError) as exc_info:
        ledger.complete_tool_call(
            "call-list",
            ToolOutputResult(
                status="success",
                output=(),
                tool_name="read_source",
            ),
        )

    error = str(exc_info.value)
    assert "call-list" in error
    assert "list_project_documents" in error
    assert "read_source" in error


def test_tool_step_ledger_rejects_mismatched_known_output_before_completion() -> None:
    ledger = ToolStepLedger()
    ledger.start_tool_call(
        tool_call_id="call-read",
        tool_name="read_source",
        tool_input=AssistantReadSourceInput(source="project", reference="Paper.pdf"),
    )

    with pytest.raises(
        ChatStreamArtifactContractError,
        match="does not match its admitted application payload",
    ):
        ledger.complete_tool_call(
            "call-read",
            ToolOutputResult(
                status="success",
                output=None,
                tool_name="read_source",
            ),
        )

    assert ledger.is_completed("call-read") is False


def test_read_source_ledger_rejects_output_for_another_collection() -> None:
    ledger = ToolStepLedger()
    ledger.start_tool_call(
        tool_call_id="call-read",
        tool_name="read_source",
        tool_input=AssistantReadSourceInput(source="project", reference="Paper.pdf"),
    )
    with pytest.raises(ChatStreamArtifactContractError, match="source must match"):
        ledger.complete_tool_call(
            "call-read",
            ToolOutputResult(
                status="success",
                tool_name="read_source",
                output=AssistantReadSourceOutput(
                    source="nlab",
                    title="Fixture nLab article",
                    text="Fixture article text.",
                    next_offset=None,
                ),
            ),
        )
    assert not ledger.is_completed("call-read")


def test_statement_tool_output_sse_emits_only_compact_completion_marker() -> None:
    output = AssistantStatementSearchResult.model_validate(
        _statement_output(current=True)
    )
    chunk = stream_tool_output_chunk(
        "call-statement",
        ToolOutputResult(
            status="success",
            output=output,
            tool_name="statement_search",
        ),
    )

    assert encode_ui_sse_chunk(chunk) == (
        'data: {"type":"tool-output-available","toolCallId":"call-statement",'
        '"output":null}\n\n'
    )


def test_live_statement_output_rejects_removed_model_fields() -> None:
    output = _statement_output(current=False)

    with pytest.raises(
        ChatStreamArtifactContractError,
        match="output is malformed",
    ):
        tool_output_result(
            ToolMessage(
                content=json.dumps(output),
                name="statement_search",
                tool_call_id="call-statement",
                artifact=_statement_artifact(),
            )
        )


def test_live_retrieval_output_rejects_historical_full_statement_shape() -> None:
    location = {
        "start_line": 20,
        "end_line": 22,
        "start_offset": None,
        "end_offset": None,
    }
    output = [
        {
            "document_id": "doc-1",
            "document_title": "Paper",
            "source_ref": "chunk-1",
            "text": "Retrieved text",
            "additional_statement_parts": [],
            "statements": [
                {
                    "name": "Theorem 1",
                    "proof": None,
                    "statement": "Historical full statement",
                    "author_label": "1",
                    "system_number": "1",
                    "used_by_names": [],
                    "statement_type": "Theorem",
                    "reference_names": [],
                    "markdown_location": {"start_line": 20, "end_line": 22},
                    "proof_markdown_location": location,
                }
            ],
        }
    ]

    with pytest.raises(
        ChatStreamArtifactContractError,
        match="output is malformed",
    ):
        tool_output_result(
            ToolMessage(
                content=json.dumps(output),
                name="retrieve_project_context",
                tool_call_id="call-retrieve",
                artifact={"sources": []},
            )
        )


def test_live_retrieval_output_rejects_unknown_current_statement_field() -> None:
    output = _retrieval_output(current=True)
    statements = output["statements"]
    assert isinstance(statements, list)
    statement = statements[0]
    assert isinstance(statement, dict)
    statement["statement_text"] = "Unexpected duplicated statement text."

    with pytest.raises(ChatStreamArtifactContractError, match="output is malformed"):
        tool_output_result(
            ToolMessage(
                content=json.dumps([output]),
                name="retrieve_project_context",
                tool_call_id="call-retrieve",
                artifact={"sources": []},
            )
        )


@pytest.mark.parametrize(
    ("tool_name", "raw_output", "typed_output", "artifact", "is_current"),
    [
        pytest.param(
            "statement_search",
            _statement_output(current=True),
            AssistantStatementSearchResult.model_validate(
                _statement_output(current=True)
            ),
            _statement_artifact(),
            True,
            id="current-statement",
        ),
        pytest.param(
            "statement_search",
            _statement_output(current=False),
            _statement_output(current=False),
            _statement_artifact(),
            False,
            id="historical-statement",
        ),
        pytest.param(
            "retrieve_project_context",
            [_retrieval_output(current=True)],
            (AssistantRetrievalResult.model_validate(_retrieval_output(current=True)),),
            {
                "sources": [
                    {
                        "citationId": "doc-1:chunk:chunk-1",
                        "sourceRef": "chunk-1",
                        "documentId": "doc-1",
                        "title": "Paper",
                        "chunkId": "chunk-1",
                        "rank": 1,
                        "score": 0.9,
                        "markdownLocation": {
                            "start_line": 20,
                            "end_line": 22,
                            "start_offset": None,
                            "end_offset": None,
                        },
                        "target": None,
                        "companions": [],
                        "snippet": "Retrieved text",
                    }
                ]
            },
            True,
            id="current-retrieval",
        ),
    ],
)
def test_raw_and_canonical_known_tool_checks_share_current_output_policy(
    tool_name: str,
    raw_output: object,
    typed_output: object,
    artifact: object,
    is_current: bool,
) -> None:
    message = ToolMessage(
        content=json.dumps(raw_output),
        name=tool_name,
        tool_call_id=f"call-{tool_name}",
        artifact=artifact,
    )
    direct_result = ToolOutputResult(
        status="success",
        output=typed_output,
        tool_name=tool_name,
    )

    if is_current:
        admitted = tool_output_result(message)
        admitted.require_known_tool_pairing(tool_name)
        direct_result.require_known_tool_pairing(tool_name)
        return

    with pytest.raises(ChatStreamArtifactContractError):
        tool_output_result(message)
    with pytest.raises(ChatStreamArtifactContractError):
        direct_result.require_known_tool_pairing(tool_name)


def test_read_file_tool_output_sse_emits_only_compact_completion_marker() -> None:
    output = AssistantReadSourceOutput.model_validate(
        {
            "source": "project",
            "title": "Paper",
            "next_offset": None,
            "text": "First line",
        }
    )
    chunk = stream_tool_output_chunk(
        "call-read",
        ToolOutputResult(
            status="success",
            output=output,
            tool_name="read_source",
        ),
    )

    assert encode_ui_sse_chunk(chunk) == (
        'data: {"type":"tool-output-available","toolCallId":"call-read",'
        '"output":null}\n\n'
    )


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(
            ToolMessage(content="[]", tool_call_id="call-list"),
            id="missing",
        ),
        pytest.param(
            ToolMessage(content="[]", name="", tool_call_id="call-list"),
            id="empty",
        ),
    ],
)
def test_tool_output_result_rejects_missing_or_empty_tool_message_name(
    message: ToolMessage,
) -> None:
    with pytest.raises(
        ChatStreamArtifactContractError,
        match="Tool message for 'call-list' tool name must be a non-empty string",
    ):
        tool_output_result(message)


@pytest.mark.parametrize(
    ("tool_name", "expected_title"),
    [
        ("read_source", "Reading source"),
        ("invented_lookup", "Unavailable tool"),
    ],
)
def test_tool_step_title_describes_known_tools(
    tool_name: str,
    expected_title: str,
) -> None:
    assert tool_step_title(tool_name) == expected_title
