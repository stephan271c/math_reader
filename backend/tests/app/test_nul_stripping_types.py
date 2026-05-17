from __future__ import annotations

from uuid import uuid4

from sqlalchemy import select

from app.chat.models import ChatMessage, ChatThread
from app.documents.models import Document, DocumentArtifact
from app.rag.models import DocumentChunk
from app.chat.enums import ChatMessageRole
from app.documents.enums import DocumentStatus
from app.projects.models import Project
from app.utils.sanitization import strip_nul_chars


def test_strip_nul_chars_removes_nested_string_nuls() -> None:
    payload = {
        "bad\x00key": [
            "a\x00b",
            {"nested": "c\x00d"},
            3,
            None,
        ],
        "unchanged": False,
    }

    assert strip_nul_chars(payload) == {
        "badkey": [
            "ab",
            {"nested": "cd"},
            3,
            None,
        ],
        "unchanged": False,
    }


async def test_document_models_strip_nul_chars_on_persist(session_factory) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        document = Document(
            id=document_id,
            title="Doc\x00 title",
            original_filename="doc\x00.pdf",
            content_type="application/\x00pdf",
            file_size=10,
            checksum_sha256="a" * 64,
            status=DocumentStatus.ocr_ready,
        )
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=b"%PDF",
            ocr_markdown="OCR\x00 markdown",
            ocr_blocks_json={"pa\x00ges": [{"content": "Block\x00 text"}]},
            resolved_statements_json={"statements": [{"statement": "A\x00 theorem"}]},
            statement_highlights_json=[{"text": "High\x00light"}],
            rag_manifest_json={"note": "RAG\x00 manifest"},
            selection_alignment_json={"line": "Selection\x00 alignment"},
        )
        chunk = DocumentChunk(
            document_id=document_id,
            chunk_id="chunk\x00-1",
            text="Chunk\x00 text",
            source_offsets={"sta\x00rt": "0\x00"},
            metadata_json={"meta": ["bad\x00value"]},
        )
        session.add_all([document, artifact, chunk])
        await session.commit()

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )

        assert document is not None
        assert artifact is not None
        assert chunk is not None
        assert document.title == "Doc title"
        assert document.original_filename == "doc.pdf"
        assert document.content_type == "application/pdf"
        assert artifact.ocr_markdown == "OCR markdown"
        assert artifact.ocr_blocks_json == {"pages": [{"content": "Block text"}]}
        assert artifact.resolved_statements_json == {
            "statements": [{"statement": "A theorem"}]
        }
        assert artifact.statement_highlights_json == [{"text": "Highlight"}]
        assert artifact.rag_manifest_json == {"note": "RAG manifest"}
        assert artifact.selection_alignment_json == {"line": "Selection alignment"}
        assert chunk.chunk_id == "chunk-1"
        assert chunk.text == "Chunk text"
        assert chunk.source_offsets == {"start": "0"}
        assert chunk.metadata_json == {"meta": ["badvalue"]}


async def test_project_and_chat_models_strip_nul_chars_on_persist(
    session_factory,
) -> None:
    project_id = uuid4()
    thread_id = uuid4()
    message_id = uuid4()
    async with session_factory() as session:
        project = Project(id=project_id, name="Pro\x00ject")
        thread = ChatThread(
            id=thread_id,
            project_id=project_id,
            title="Thread\x00 title",
            document_ids_json=["doc\x001"],
        )
        message = ChatMessage(
            id=message_id,
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="Hello\x00 chat",
            metadata_json={"tool\x00": "meta\x00data"},
        )
        session.add_all([project, thread, message])
        await session.commit()

    async with session_factory() as session:
        project = await session.get(Project, project_id)
        thread = await session.get(ChatThread, thread_id)
        message = await session.get(ChatMessage, message_id)

        assert project is not None
        assert thread is not None
        assert message is not None
        assert project.name == "Project"
        assert thread.title == "Thread title"
        assert thread.document_ids_json == ["doc1"]
        assert message.content == "Hello chat"
        assert message.metadata_json == {"tool": "metadata"}
