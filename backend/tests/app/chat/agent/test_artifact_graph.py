"""The installed Deep Agents stack preserves evidence through parent/child writes."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.streaming.tool_parts import tool_data_chunks, tool_output_result
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.projects.artifact_citations import ArtifactReadEvidence, ArtifactTaskResult
from app.projects.artifacts import ProjectArtifactService
from doc_processing.layout.artifacts.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    build_pdf_line_index,
)
from doc_processing.selection.alignment import ALIGNMENT_VERSION
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
    create_test_pdf_chat_agent,
)


async def test_real_agent_stack_keeps_pdf_provenance_and_subagent_saved_receipts(
    app_factory, session_factory
) -> None:
    source_text = "Every finite group has an identity element."
    (
        project_id,
        document_id,
    ) = await app_factory.create_project_with_alignment_ready_document(
        title="Group theory", markdown_text=source_text
    )
    async with session_factory.begin() as session:
        document = await session.get(Document, document_id)
        source = await session.get(DocumentArtifact, document_id)
        assert document is not None and source is not None and source.source_pdf
        line_index = build_pdf_line_index(source.source_pdf)
        source.pdf_line_index_json = line_index.to_payload()
        source.pdf_line_index_version = PDF_LINE_INDEX_VERSION
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=ALIGNMENT_VERSION,
                pipeline_generation_id=document.pipeline_generation_id,
                ocr_revision=source.ocr_revision,
                alignment_json={
                    "mappings": [
                        {
                            "markdown_start": 0,
                            "markdown_end": len(source_text),
                            "global_pdf_line_index": 0,
                        }
                    ]
                },
            )
        )

    citation = f"[source:{document_id}:read:1-1]"
    initial_note = f"# Roadmap\nDraft explanation {citation}."
    child_note = f"# Follow-up\nDerived explanation {citation}."
    calls = [
        (
            "read_file",
            {"file_path": f"/documents/{document_id}.md", "offset": 0, "limit": 1},
            "parent-read",
        ),
        (
            "write_file",
            {"file_path": "/notes/roadmap.md", "content": initial_note},
            "parent-write",
        ),
        (
            "task",
            {
                "description": "Revise the saved roadmap and save a follow-up using its original source citation.",
                "subagent_type": "general-purpose",
            },
            "parent-task",
        ),
        (
            "edit_file",
            {
                "file_path": "/notes/roadmap.md",
                "old_string": "Draft explanation",
                "new_string": "Revised explanation",
            },
            "child-edit",
        ),
        (
            "write_file",
            {"file_path": "/notes/follow-up.md", "content": child_note},
            "child-write",
        ),
    ]
    model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": name, "args": arguments, "id": call_id}],
            )
            for name, arguments, call_id in calls
        ]
        + [
            AIMessage(content="The child saved both notes."),
            AIMessage(content="All notes are saved."),
        ]
    )
    agent = create_test_pdf_chat_agent(
        model=model,
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )
    result = await agent.ainvoke(
        {
            "messages": [
                HumanMessage(content="Read the PDF and prepare cited project notes.")
            ]
        },
        config={"configurable": {"thread_id": "artifact-stack"}, "recursion_limit": 40},
        context=_pdf_chat_model_call_context(project_id=str(project_id)),
    )
    messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert [(message.name, message.status) for message in messages] == [
        ("read_file", "success"),
        ("write_file", "success"),
        ("task", "success"),
    ]
    read, write, task = messages
    assert read.artifact["exact_source_text"] == source_text
    assert read.artifact["source"]["citationId"] == f"{document_id}:read:1-1"
    assert source_text in read.content and citation in read.content
    assert write.artifact["kind"] == "saved_artifact"
    assert write.artifact["project_id"] == str(project_id)
    receipt = ArtifactTaskResult.model_validate(task.artifact)
    assert [item.filename for item in receipt.receipts] == [
        "roadmap.md",
        "follow-up.md",
    ]
    assert receipt.receipts[0].artifact_id == write.artifact["artifact_id"]
    assert result["messages"][-1].content == "All notes are saved."

    service = ProjectArtifactService(session_factory)
    roadmap = await service.read_by_filename(project_id, "roadmap.md")
    follow_up = await service.read_by_filename(project_id, "follow-up.md")
    assert roadmap.content == initial_note.replace("Draft", "Revised")
    assert follow_up.content == child_note
    for artifact in (roadmap, follow_up):
        assert len(artifact.citation_provenance.sources) == 1
        evidence = artifact.citation_provenance.sources[0]
        assert isinstance(evidence, ArtifactReadEvidence)
        assert evidence.exact_model_visible_text == source_text
        assert evidence.artifact.source.document_id == str(document_id)
        public = artifact.model_dump(mode="json", by_alias=True)
        public_source = public["citation_parts"][0]["data"]["source"]
        assert public_source["documentId"] == str(document_id)
        assert public_source["regions"][0]["page_index"] == 0
        assert (
            public_source["regions"][0]["rect"]["x1"]
            > public_source["regions"][0]["rect"]["x0"]
        )

    for message in messages:
        projected = tool_output_result(message)
        chunks = tool_data_chunks(
            message.tool_call_id, projected, current_pdf_document_id=str(document_id)
        )
        assert chunks
