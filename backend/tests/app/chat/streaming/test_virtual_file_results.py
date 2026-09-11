from __future__ import annotations

import json
from uuid import UUID

import pytest
from langchain_core.messages import ToolMessage

from app.chat.agent.tool.registration import canonicalize_pdf_chat_tool_input
from app.chat.assistant_payloads import compact_tool_input_summary
from app.chat.message_parts import (
    assistant_message_parts,
    clone_message_parts,
    message_parts_from_storage,
    message_parts_to_storage,
)
from app.chat.public_metadata import project_public_message_parts
from app.chat.streaming.mapper import AssistantStreamState
from app.chat.streaming.protocol import encode_ui_sse_chunk
from app.chat.streaming.tool_parts import (
    tool_data_chunks,
    tool_output_result,
    tool_step_title,
)


MESSAGE_ID = UUID("10000000-0000-4000-8000-000000000001")
PROJECT_ID = "10000000-0000-4000-8000-000000000002"
ARTIFACT_ID = "10000000-0000-4000-8000-000000000003"


@pytest.mark.parametrize(
    ("name", "arguments", "summary"),
    [
        ("ls", {"path": "/documents/"}, "/documents/"),
        (
            "read_file",
            {"file_path": "/documents/paper.md", "offset": 0, "limit": 25},
            "/documents/paper.md, starting at offset 0, up to 25 lines",
        ),
        (
            "write_file",
            {"file_path": "/notes/roadmap.md", "content": "Private full note"},
            "/notes/roadmap.md",
        ),
        (
            "edit_file",
            {
                "file_path": "/notes/roadmap.md",
                "old_string": "Private old text",
                "new_string": "Private replacement",
                "replace_all": True,
            },
            "/notes/roadmap.md",
        ),
        (
            "grep",
            {"pattern": "lemma", "path": "/documents/", "max_count": 5},
            "Find: lemma in /documents/",
        ),
        (
            "task",
            {"description": "Summarize the proof", "subagent_type": "general-purpose"},
            "general-purpose: Summarize the proof",
        ),
    ],
)
def test_native_file_inputs_have_bounded_public_summaries(name, arguments, summary):
    admitted = canonicalize_pdf_chat_tool_input(tool_name=name, tool_input=arguments)
    assert compact_tool_input_summary(admitted).summary == summary
    assert tool_step_title(name) != "Unavailable tool"


@pytest.mark.parametrize("from_saved_note", [False, True])
def test_native_pdf_read_preserves_exact_window_navigation(from_saved_note):
    artifact = {
        "kind": "project",
        "documentId": "pdf-one",
        "title": "Paper",
        "requestedOffset": 3,
        "effectiveLimit": 2,
        "totalLines": 9,
        "startLine": 3,
        "endLine": 4,
        "truncatedBy": "line_limit",
        "exact_source_text": "First exact line\nSecond exact line",
        "source": {
            "citationId": "pdf-one:read:3-4",
            "documentId": "pdf-one",
            "title": "Paper",
            "startLine": 3,
            "endLine": 4,
            "target": {
                "kind": "lines",
                "regions": [
                    {"page_index": 1, "bbox_2d": [1, 2, 3, 4], "global_line_index": 2}
                ],
            },
        },
    }
    original_text = "First exact line\nSecond exact line"
    result = tool_output_result(
        ToolMessage(
            name="read_file",
            tool_call_id="read-pdf",
            content=(
                "1\tGenerated plan [source:pdf-one:read:3-4]"
                if from_saved_note
                else "3\tFirst exact line\n4\tSecond exact line\nCitation reference: [source:pdf-one:read:3-4]"
            ),
            artifact=(
                {
                    "kind": "saved_artifact_read",
                    "citation_provenance": {
                        "version": 1,
                        "sources": [
                            {
                                "kind": "project_read",
                                "artifact": artifact,
                                "exact_model_visible_text": original_text,
                            }
                        ],
                    },
                }
                if from_saved_note
                else artifact
            ),
        )
    )
    artifact["source"]["target"]["regions"][0]["page_index"] = 8
    (chunk,) = tool_data_chunks(
        "read-pdf", result, current_pdf_document_id="another-pdf"
    )
    data = chunk.model_dump(mode="json", by_alias=True)["data"]
    assert data["show_document_label"] is True
    assert data["source"]["startLine"] == 3
    assert data["source"]["endLine"] == 4
    assert data["source"]["regions"] == [
        {"page_index": 1, "rect": {"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}}
    ]
    assert data["preview"] == original_text


def test_native_external_read_retains_original_evidence_and_locator():
    entry = {
        "source": "wikipedia",
        "article_id": "wikipedia:Synthetic_group_entry",
        "upstream_source_key": "Synthetic_group_entry",
        "title": "Synthetic group entry",
        "canonical_url": "https://en.wikipedia.org/wiki/Synthetic_group_entry",
        "section_label_or_tag": None,
        "exact_model_visible_text": "A group has an identity.",
        "canonical_text": "A group has an identity.",
        "display_markdown": "A group has an **identity**.",
        "result_kind": "fetch",
        "source_ref": "ext-identity",
        "start_offset": 0,
        "end_offset": 24,
        "canonical_source_length": 24,
    }
    result = tool_output_result(
        ToolMessage(
            name="read_file",
            tool_call_id="read-external",
            content="source_ref: ext-identity\n1\tA group has an identity.",
            artifact={"kind": "external", "entries": [entry]},
        )
    )
    entry["exact_model_visible_text"] = "Later source text changed."
    (chunk,) = tool_data_chunks("read-external", result)
    data = chunk.model_dump(mode="json", by_alias=True)["data"]
    assert data["entries"][0]["sourceRef"] == "ext-identity"
    assert data["entries"][0]["content"] == "A group has an identity."
    assert data["entries"][0]["previewMarkdown"] == "A group has an **identity**."


@pytest.mark.parametrize("tool_name", ["write_file", "edit_file"])
def test_committed_receipt_survives_live_storage_reload_and_fork(tool_name):
    receipt = {
        "kind": "saved_artifact",
        "project_id": PROJECT_ID,
        "artifact_id": ARTIFACT_ID,
        "filename": "roadmap.md",
        "title": "A roadmap",
        "updated_at": "2026-09-11T12:00:00Z",
    }
    arguments = (
        {"file_path": "/notes/roadmap.md", "content": "Plan"}
        if tool_name == "write_file"
        else {
            "file_path": "/notes/roadmap.md",
            "old_string": "Plan",
            "new_string": "Updated",
        }
    )
    state = AssistantStreamState(assistant_message_id=MESSAGE_ID)
    state.start_tool_call(
        tool_call_id="write-1",
        tool_name=tool_name,
        tool_input=canonicalize_pdf_chat_tool_input(
            tool_name=tool_name, tool_input=arguments
        ),
        title=tool_step_title(tool_name),
    )
    result = tool_output_result(
        ToolMessage(
            name=tool_name,
            tool_call_id="write-1",
            content="Updated file successfully",
            artifact=receipt,
        )
    )
    chunks = tool_data_chunks("write-1", result)
    state.complete_tool_call(
        tool_call_id="write-1", output_result=result, data_chunks=chunks
    )
    document = assistant_message_parts(
        message_id=MESSAGE_ID, ui_parts=state.completed().persisted_ui_parts
    )
    reloaded = message_parts_from_storage(
        clone_message_parts(
            message_parts_to_storage(document), source_message_id=MESSAGE_ID
        ),
        message_id=MESSAGE_ID,
    )
    public_parts = project_public_message_parts(reloaded)
    saved = public_parts[1].model_dump(mode="json", by_alias=True)
    live = json.loads(encode_ui_sse_chunk(chunks[0]).removeprefix("data: "))
    assert saved == live
    assert saved["data"] == {
        key: value for key, value in receipt.items() if key != "kind"
    } | {"toolCallId": "write-1"}
    assert public_parts[0].type == f"tool-{tool_name}"


def test_internal_file_writes_and_failed_note_writes_do_not_emit_receipts():
    for message in (
        ToolMessage(
            name="write_file",
            tool_call_id="internal",
            content="Updated file /memory/context.md",
        ),
        ToolMessage(
            name="write_file",
            tool_call_id="failed",
            content="Unable to write",
            status="error",
        ),
    ):
        assert tool_data_chunks(message.tool_call_id, tool_output_result(message)) == ()


@pytest.mark.parametrize("status", ["success", "error"])
def test_task_receipts_survive_a_later_child_failure(status):
    receipts = [
        {
            "kind": "saved_artifact",
            "project_id": PROJECT_ID,
            "artifact_id": ARTIFACT_ID,
            "filename": "roadmap.md",
            "title": "A roadmap",
            "updated_at": "2026-09-11T12:00:00Z",
        },
        {
            "kind": "saved_artifact",
            "project_id": PROJECT_ID,
            "artifact_id": "10000000-0000-4000-8000-000000000004",
            "filename": "proof.md",
            "title": "Proof",
            "updated_at": "2026-09-11T12:01:00Z",
        },
    ]
    result = tool_output_result(
        ToolMessage(
            name="task",
            tool_call_id="delegated",
            status=status,
            content="Finished" if status == "success" else "Later step failed",
            artifact={"kind": "saved_artifacts", "receipts": receipts},
        )
    )
    chunks = tool_data_chunks("delegated", result)
    assert [chunk.type for chunk in chunks] == ["data-saved-artifact-result"] * 2
    assert [chunk.data.artifact_id for chunk in chunks] == [
        receipt["artifact_id"] for receipt in receipts
    ]
