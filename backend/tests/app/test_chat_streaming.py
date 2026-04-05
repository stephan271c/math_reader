from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.models.chat import ChatRun
from app.models.document import Document, DocumentArtifact
from app.models.enums import DocumentStatus


def _parse_sse(body: str) -> list[str]:
    events: list[str] = []
    for line in body.splitlines():
        if line.startswith("event: "):
            events.append(line.removeprefix("event: "))
    return events


async def _seed_ready_document(session_factory, document_id: str) -> None:
    async with session_factory() as session:
        document = await session.scalar(
            select(Document)
            .options(selectinload(Document.artifact))
            .where(Document.id == UUID(document_id))
        )
        assert document is not None
        document.status = DocumentStatus.ocr_ready
        artifact = document.artifact
        if artifact is None:
            artifact = DocumentArtifact(document_id=document.id)
            session.add(artifact)
        artifact.ocr_markdown = "Selected text appears in markdown."
        artifact.ocr_blocks_json = {
            "pages": [[{"index": 3, "bbox_2d": [0, 0, 50, 10], "content": "Selected text"}]]
        }
        await session.commit()


async def test_chat_selection_and_resume_streams_persist_runs(client, session_factory, pdf_bytes: bytes) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Analysis"})).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(session_factory, document["id"])

    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/threads",
            json={"title": "Chat", "document_ids": [document["id"]]},
        )
    ).json()

    chat_response = await client.post(
        f"/api/v1/threads/{thread['id']}/runs/stream",
        json={"content": "Summarize the paper"},
    )
    assert chat_response.status_code == 200
    chat_events = _parse_sse(chat_response.text)
    assert chat_events[:5] == [
        "run_started",
        "heartbeat",
        "message_started",
        "tool_start",
        "tool_result",
    ]
    assert chat_events[-2:] == ["message_completed", "run_completed"]
    assert chat_events.count("text_delta") >= 1

    selection_response = await client.post(
        f"/api/v1/threads/{thread['id']}/selection-runs/stream",
        json={
            "document_id": document["id"],
            "page_index": 0,
            "rects": [{"x0": 0, "y0": 0, "x1": 50, "y1": 10}],
            "text": "Selected text",
        },
    )
    assert selection_response.status_code == 200
    selection_events = _parse_sse(selection_response.text)
    assert selection_events[0] == "run_started"
    assert selection_events[-1] == "run_completed"

    messages_response = await client.get(f"/api/v1/threads/{thread['id']}/messages")
    assert messages_response.status_code == 200
    messages = messages_response.json()
    assert len(messages) == 4
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"
    assert messages[2]["selection_payload"]["document_id"] == document["id"]
    assert "snippet" in messages[2]["selection_context"]

    async with session_factory() as session:
        runs = (await session.scalars(select(ChatRun).order_by(ChatRun.created_at.asc()))).all()
        assert len(runs) == 2
        source_run_id = str(runs[0].id)

    resume_response = await client.post(f"/api/v1/threads/{thread['id']}/runs/{source_run_id}/resume")
    assert resume_response.status_code == 200
    resume_events = _parse_sse(resume_response.text)
    assert resume_events[0] == "run_started"
    assert resume_events[-1] == "run_completed"
