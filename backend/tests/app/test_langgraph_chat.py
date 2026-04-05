from __future__ import annotations

from uuid import UUID

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.langgraph.pdf_chat import create_graph
from app.langgraph.scope import extract_scope
from app.models.document import Document, DocumentArtifact, DocumentChunk
from app.models.enums import DocumentStatus


async def _seed_ready_document(session_factory, document_id: str) -> None:
    async with session_factory() as session:
        document = await session.scalar(
            select(Document)
            .options(selectinload(Document.artifact), selectinload(Document.chunks))
            .where(Document.id == UUID(document_id))
        )
        assert document is not None
        document.status = DocumentStatus.ocr_ready
        artifact = document.artifact
        if artifact is None:
            artifact = DocumentArtifact(document_id=document.id)
            session.add(artifact)
        artifact.ocr_markdown = (
            "Selected text appears in markdown.\n"
            "This theorem statement is stored for retrieval."
        )
        artifact.ocr_blocks_json = {
            "pages": [[{"index": 3, "bbox_2d": [0, 0, 50, 10], "content": "Selected text"}]]
        }
        session.add(
            DocumentChunk(
                document_id=document.id,
                chunk_id="chunk-1",
                text="This theorem statement is stored for retrieval.",
                source_offsets={"start": 0, "end": 41},
                metadata_json={"page": 0},
            )
        )
        await session.commit()


def test_extract_scope_reads_project_and_document_ids() -> None:
    scope = extract_scope(
        {
            "configurable": {
                "project_id": "9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
                "document_ids": ["e0a5a4a8-6f71-48c8-b91d-33ac8d004733"],
            }
        }
    )

    assert str(scope.project_id) == "9db6430f-139d-4c7d-a5ea-1659c16fe3d4"
    assert [str(document_id) for document_id in scope.document_ids] == [
        "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
    ]


async def test_graph_persists_messages_and_handles_selection(
    client, session_factory, monkeypatch, pdf_bytes: bytes
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "LangGraph"})).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(session_factory, document["id"])

    monkeypatch.setattr("app.langgraph.pdf_chat.get_session_factory", lambda: session_factory)

    graph = create_graph(checkpointer=MemorySaver())
    config = {
        "configurable": {
            "thread_id": "thread-1",
            "project_id": project["id"],
            "document_ids": [document["id"]],
        }
    }

    first = await graph.ainvoke(
        {"messages": [HumanMessage(content="Find the theorem statement")]},
        config=config,
    )
    first_messages = first["messages"]
    assert len(first_messages) == 2
    assert "Retrieved context:" in first_messages[-1].content
    assert "theorem statement" in first_messages[-1].content.lower()

    second = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Use the selected snippet")],
            "selection": {
                "document_id": document["id"],
                "page_index": 0,
                "rects": [{"x0": 0, "y0": 0, "x1": 50, "y1": 10}],
                "text": "Selected text",
            },
        },
        config=config,
    )
    second_messages = second["messages"]
    assert len(second_messages) == 4
    assert "Selection context:" in second_messages[-1].content
    assert "Selected text" in second_messages[-1].content
