from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage, ChatThread
from app.documents.alignment.sources import AlignmentSourceOcrNotReadyError
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.documents.repositories.documents import DocumentsRepository
from app.ingestion.models import ExtractionPipelineConfigRecord
from app.projects.models import Project, ProjectDocument
from app.statement_index.models import DocumentStatement
from doc_processing.layout.artifacts.ocr_blocks import OcrBlocksPayload
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.selection.source_hashes import (
    AlignmentSourceSnapshot,
    build_artifact_source_digest_update,
)
from tests.app.factories import (
    AppTestFactory,
    _UNSET,
    partial_non_alignment_ocr_blocks_json,
    partial_non_alignment_ocr_source_pdf,
)
from tests.ocr_source_fixtures import one_page_pdf_with_text


def _ocr_blocks_payload(content: str) -> OcrBlocksPayload:
    return [
        [
            {
                "index": 0,
                "label": "text",
                "native_label": "text",
                "bbox_2d": [0, 0, 10, 10],
                "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]],
                "content": content,
            }
        ]
    ]


async def test_app_factory_add_artifact_preserves_updates_and_clears_fields(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id = await app_factory.create_document()
    ocr_blocks = _ocr_blocks_payload("old")
    rag_manifest = {"chunk_count": 1}
    source_pdf = one_page_pdf_with_text("old")
    await app_factory.add_artifact(
        document_id,
        source_pdf=source_pdf,
        ocr_markdown="old",
        ocr_blocks_json=ocr_blocks,
        rag_manifest_json=rag_manifest,
    )

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)

    assert artifact is not None
    assert artifact.source_pdf == source_pdf
    assert artifact.ocr_markdown == "old"
    assert artifact.ocr_blocks_json == ocr_blocks
    assert artifact.rag_manifest_json == rag_manifest
    assert artifact.source_pdf_sha256 is not None
    old_markdown_sha256 = artifact.ocr_markdown_sha256
    assert old_markdown_sha256 is not None
    assert artifact.ocr_blocks_sha256 is not None

    await app_factory.add_artifact(document_id, ocr_markdown="new")

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)

    assert artifact is not None
    assert artifact.source_pdf == source_pdf
    assert artifact.ocr_markdown == "new"
    assert artifact.ocr_blocks_json == ocr_blocks
    assert artifact.rag_manifest_json == rag_manifest
    assert artifact.source_pdf_sha256 is not None
    assert artifact.ocr_markdown_sha256 != old_markdown_sha256
    assert artifact.ocr_markdown_sha256 is not None
    assert artifact.ocr_blocks_sha256 is not None

    await app_factory.add_artifact(document_id, source_pdf=None)

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)

    assert artifact is not None
    assert artifact.source_pdf is None
    assert artifact.source_pdf_sha256 is None
    assert artifact.ocr_markdown == "new"
    assert artifact.ocr_markdown_sha256 is not None
    assert artifact.ocr_blocks_json == ocr_blocks
    assert artifact.ocr_blocks_sha256 is not None
    assert artifact.rag_manifest_json == rag_manifest


async def test_app_factory_project_linked_ocr_helpers_create_partial_artifacts(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    (
        created_project_id,
        created_document_id,
    ) = await app_factory.create_project_with_ocr_document()
    existing_project_id = await app_factory.create_project()

    added_document_id = await app_factory.add_project_document(
        existing_project_id,
        title="Added",
    )

    async with session_factory() as session:
        created_document = await session.get(Document, created_document_id)
        created_artifact = await session.get(DocumentArtifact, created_document_id)
        created_link = await _project_document_link(
            session,
            project_id=created_project_id,
            document_id=created_document_id,
        )
        added_document = await session.get(Document, added_document_id)
        added_artifact = await session.get(DocumentArtifact, added_document_id)
        added_link = await _project_document_link(
            session,
            project_id=existing_project_id,
            document_id=added_document_id,
        )

    assert created_document is not None
    assert created_document.status == DocumentStatus.ocr_ready
    assert created_link is not None
    assert created_artifact is not None
    assert created_artifact.ocr_markdown == "line 1\nline 2\nline 3\nline 4\n"
    assert created_artifact.source_pdf == partial_non_alignment_ocr_source_pdf()
    assert created_artifact.ocr_blocks_json == partial_non_alignment_ocr_blocks_json()
    assert created_artifact.source_pdf_sha256 is not None
    assert created_artifact.ocr_markdown_sha256 is not None
    assert created_artifact.ocr_blocks_sha256 is not None

    assert added_document is not None
    assert added_document.title == "Added"
    assert added_document.status == DocumentStatus.ocr_ready
    assert added_link is not None
    assert added_artifact is not None
    assert added_artifact.ocr_markdown == "OCR text for Added"
    assert added_artifact.source_pdf == partial_non_alignment_ocr_source_pdf()
    assert added_artifact.ocr_blocks_json == partial_non_alignment_ocr_blocks_json()
    assert added_artifact.source_pdf_sha256 is not None
    assert added_artifact.ocr_markdown_sha256 is not None
    assert added_artifact.ocr_blocks_sha256 is not None


async def test_app_factory_create_ocr_pending_document_creates_source_artifact(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id = await app_factory.create_ocr_pending_document(
        source_pdf=b"%PDF-source",
        annotated_pdf=b"%PDF-annotated",
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)

    assert document is not None
    assert document.status == DocumentStatus.ocr_pending
    assert artifact is not None
    assert artifact.source_pdf == b"%PDF-source"
    assert artifact.source_pdf_sha256 is not None
    assert artifact.annotated_pdf == b"%PDF-annotated"
    assert artifact.annotated_pdf_sha256 is not None


async def test_app_factory_create_ocr_ready_document_creates_hashed_ocr_artifact(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    ocr_blocks = _ocr_blocks_payload("OCR text")
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="OCR text",
        ocr_blocks_json=ocr_blocks,
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)

    assert document is not None
    assert document.status == DocumentStatus.ocr_ready
    assert artifact is not None
    assert artifact.ocr_markdown == "OCR text"
    assert artifact.ocr_blocks_json == ocr_blocks
    assert artifact.source_pdf_sha256 is not None
    assert artifact.ocr_markdown_sha256 is not None
    assert artifact.ocr_blocks_sha256 is not None


async def test_app_factory_mark_ocr_ready_updates_document_and_source_artifact(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    preserved_source_pdf = one_page_pdf_with_text("original")
    replacement_source_pdf = one_page_pdf_with_text("replacement")
    replace_blocks = _ocr_blocks_payload("replacement")
    document_id = await app_factory.create_document(title="Uploaded")
    await app_factory.add_artifact(document_id, source_pdf=preserved_source_pdf)

    await app_factory.mark_ocr_ready(
        document_id,
        title="Ready",
        source_pdf=_UNSET,
        ocr_markdown="Preserved source OCR",
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)

    assert document is not None
    assert document.title == "Ready"
    assert document.status == DocumentStatus.ocr_ready
    assert artifact is not None
    assert artifact.source_pdf == preserved_source_pdf
    assert artifact.ocr_markdown == "Preserved source OCR"
    assert artifact.ocr_blocks_json == partial_non_alignment_ocr_blocks_json()
    expected_digests = build_artifact_source_digest_update(
        markdown_text=artifact.ocr_markdown,
        ocr_blocks=artifact.ocr_blocks_json,
        source_pdf=artifact.source_pdf,
    )
    assert _artifact_source_hashes(artifact) == (
        expected_digests.ocr_markdown_sha256,
        expected_digests.ocr_blocks_sha256,
        expected_digests.source_pdf_sha256,
    )

    await app_factory.mark_ocr_ready(
        document_id,
        source_pdf=replacement_source_pdf,
        ocr_markdown="Replacement OCR",
        ocr_blocks_json=replace_blocks,
    )

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)

    assert artifact is not None
    assert artifact.source_pdf == replacement_source_pdf
    assert artifact.ocr_markdown == "Replacement OCR"
    assert artifact.ocr_blocks_json == replace_blocks
    expected_digests = build_artifact_source_digest_update(
        markdown_text=artifact.ocr_markdown,
        ocr_blocks=artifact.ocr_blocks_json,
        source_pdf=artifact.source_pdf,
    )
    assert _artifact_source_hashes(artifact) == (
        expected_digests.ocr_markdown_sha256,
        expected_digests.ocr_blocks_sha256,
        expected_digests.source_pdf_sha256,
    )

    await app_factory.mark_ocr_ready(document_id, source_pdf=None)

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)

    assert artifact is not None
    assert artifact.source_pdf is None
    expected_digests = build_artifact_source_digest_update(
        markdown_text=artifact.ocr_markdown,
        ocr_blocks=artifact.ocr_blocks_json,
        source_pdf=artifact.source_pdf,
    )
    assert _artifact_source_hashes(artifact) == (
        expected_digests.ocr_markdown_sha256,
        expected_digests.ocr_blocks_sha256,
        expected_digests.source_pdf_sha256,
    )


async def test_app_factory_partial_ocr_defaults_are_not_alignment_ready(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id = await app_factory.create_ocr_ready_document()

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        assert artifact.source_pdf == partial_non_alignment_ocr_source_pdf()
        assert artifact.ocr_blocks_json == partial_non_alignment_ocr_blocks_json()

        with pytest.raises(AlignmentSourceOcrNotReadyError, match="retained text"):
            await DocumentsRepository(session).get_alignment_page_build_source(
                document_id
            )


async def test_app_factory_create_alignment_ready_document_creates_coherent_source(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id = await app_factory.create_alignment_ready_document(
        markdown_text="Mapped markdown."
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        source = await DocumentsRepository(session).get_alignment_page_build_source(
            document_id
        )

    assert document is not None
    assert document.status == DocumentStatus.ocr_ready
    assert artifact is not None
    assert isinstance(artifact.source_pdf, bytes)
    assert isinstance(artifact.ocr_markdown, str)
    assert isinstance(artifact.ocr_blocks_json, list)
    assert artifact.ocr_markdown == "Mapped markdown."
    assert artifact.ocr_blocks_json != partial_non_alignment_ocr_blocks_json()
    assert source is not None
    assert source.document_id == document_id
    assert source.source == AlignmentSourceSnapshot(
        content=CanonicalOcrContent.from_persisted(
            markdown=artifact.ocr_markdown,
            blocks=artifact.ocr_blocks_json,
        ),
        source_pdf=artifact.source_pdf,
        source_pdf_sha256=artifact.source_pdf_sha256,
    )
    assert (
        artifact.ocr_markdown_sha256 == source.source.source_hashes.ocr_markdown_sha256
    )
    assert artifact.ocr_blocks_sha256 == source.source.source_hashes.ocr_blocks_sha256
    assert artifact.source_pdf_sha256 == source.source.source_hashes.source_pdf_sha256


async def test_app_factory_create_project_with_alignment_ready_document_links_source(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    (
        project_id,
        document_id,
    ) = await app_factory.create_project_with_alignment_ready_document(
        markdown_text="Project mapped markdown."
    )

    async with session_factory() as session:
        link = await session.scalar(
            select(ProjectDocument).where(
                ProjectDocument.project_id == project_id,
                ProjectDocument.document_id == document_id,
            )
        )
        source = await DocumentsRepository(session).get_alignment_page_build_source(
            document_id
        )

    assert link is not None
    assert source is not None
    assert source.source.content.markdown == "Project mapped markdown."


async def test_app_factory_create_statement_ready_document_can_seed_index(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id = await app_factory.create_statement_ready_document(
        resolved_statements={
            "statements": [
                {
                    "index": 0,
                    "type": "Lemma",
                    "author_label": "4.5",
                    "system_number": "1",
                    "statement": "Lemma 4.5.",
                }
            ]
        }
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        statement = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id
            )
        )

    assert document is not None
    assert document.status == DocumentStatus.statements_ready
    assert statement is not None
    assert statement.statement_text == "Lemma 4.5."


async def test_app_factory_request_extraction_config_preserves_handoff_contract(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id = await app_factory.create_document()
    expires_at = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)

    config_id = await app_factory.request_extraction_config_record(
        document_id=document_id,
        api_key="frontend-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=12345,
        reasoning_effort="medium",
        expires_at=expires_at,
    )

    async with session_factory() as session:
        record = await session.get(
            ExtractionPipelineConfigRecord,
            config_id,
        )

    assert record is not None
    assert record.document_id == document_id
    assert record.source == "request"
    assert record.api_key == "frontend-key"
    assert record.model == "openrouter/owl-alpha"
    assert record.provider == "openrouter"
    assert record.base_url == "https://openrouter.ai/api/v1"
    assert record.chunk_limit == 12345
    assert record.reasoning_effort == "medium"
    assert _as_utc(record.expires_at) == expires_at
    assert record.consumed_at is None
    assert app_factory.database_extraction_config_reference(config_id) == {
        "kind": "database",
        "config_id": str(config_id),
    }


async def test_app_factory_env_backed_extraction_config_omits_api_key(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id = await app_factory.create_document()
    expires_at = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)

    config_id = await app_factory.env_backed_extraction_config_record(
        document_id=document_id,
        api_key="env-secret",
        model="env-model",
        provider="openrouter",
        base_url="https://env.test/v1",
        chunk_limit=54321,
        reasoning_effort="low",
        expires_at=expires_at,
    )

    async with session_factory() as session:
        record = await session.get(
            ExtractionPipelineConfigRecord,
            config_id,
        )

    assert record is not None
    assert record.document_id == document_id
    assert record.source == "environment"
    assert record.api_key is None
    assert record.model == "env-model"
    assert record.provider == "openrouter"
    assert record.base_url == "https://env.test/v1"
    assert record.chunk_limit == 54321
    assert record.reasoning_effort == "low"
    assert _as_utc(record.expires_at) == expires_at
    assert record.consumed_at is None


async def test_app_factory_expired_extraction_config_is_already_expired(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id = await app_factory.create_document()

    before_expired_config = datetime.now(UTC)
    config_id = await app_factory.expired_extraction_config_record(
        document_id=document_id
    )

    async with session_factory() as session:
        expired = await session.get(ExtractionPipelineConfigRecord, config_id)

    assert expired is not None
    assert _as_utc(expired.expires_at) < before_expired_config
    assert expired.consumed_at is None


async def test_app_factory_consumed_extraction_config_preserves_consumed_at(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id = await app_factory.create_document()
    consumed_at = datetime(2026, 6, 15, 13, 0, tzinfo=UTC)

    config_id = await app_factory.consumed_extraction_config_record(
        document_id=document_id,
        consumed_at=consumed_at,
    )

    async with session_factory() as session:
        consumed = await session.get(ExtractionPipelineConfigRecord, config_id)

    assert consumed is not None
    assert consumed.consumed_at is not None
    assert _as_utc(consumed.consumed_at) == consumed_at


async def test_app_factory_create_thread_and_seed_messages_contract(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    existing_project_id = await app_factory.create_project()
    reused_project_id, reused_thread_id = await app_factory.create_thread(
        project_id=existing_project_id,
        title="Existing project chat",
    )
    generated_project_id, generated_thread_id = await app_factory.create_thread(
        title="Generated project chat",
    )

    messages = [
        (ChatMessageRole.human, "first human"),
        (ChatMessageRole.ai, "first assistant"),
        (ChatMessageRole.human, "second human"),
        (ChatMessageRole.ai, "second assistant"),
    ]
    message_ids = await app_factory.seed_messages(
        reused_thread_id,
        messages,
        metadata_by_index={1: {"source": "assistant"}},
    )
    no_turn_message_ids = await app_factory.seed_messages(
        generated_thread_id,
        [(ChatMessageRole.human, "no turn"), (ChatMessageRole.ai, "also no turn")],
        with_turn_ids=False,
    )

    async with session_factory() as session:
        reused_thread = await session.get(ChatThread, reused_thread_id)
        generated_thread = await session.get(ChatThread, generated_thread_id)
        generated_project = await session.get(Project, generated_project_id)
        persisted_messages = list(
            await session.scalars(
                select(ChatMessage)
                .where(ChatMessage.id.in_(message_ids))
                .order_by(ChatMessage.created_at)
            )
        )
        no_turn_messages = list(
            await session.scalars(
                select(ChatMessage)
                .where(ChatMessage.id.in_(no_turn_message_ids))
                .order_by(ChatMessage.created_at)
            )
        )

    assert reused_project_id == existing_project_id
    assert reused_thread is not None
    assert reused_thread.project_id == existing_project_id
    assert generated_project is not None
    assert generated_thread is not None
    assert generated_thread.project_id == generated_project_id

    assert [message.id for message in persisted_messages] == message_ids
    assert [message.role for message in persisted_messages] == [
        ChatMessageRole.human,
        ChatMessageRole.ai,
        ChatMessageRole.human,
        ChatMessageRole.ai,
    ]
    assert [message.content for message in persisted_messages] == [
        "first human",
        "first assistant",
        "second human",
        "second assistant",
    ]
    assert persisted_messages[0].turn_id is not None
    assert persisted_messages[1].turn_id == persisted_messages[0].turn_id
    assert persisted_messages[2].turn_id is not None
    assert persisted_messages[2].turn_id != persisted_messages[0].turn_id
    assert persisted_messages[3].turn_id == persisted_messages[2].turn_id
    assert [message.metadata_json for message in persisted_messages] == [
        None,
        {"source": "assistant"},
        None,
        None,
    ]
    assert [_as_utc(message.created_at) for message in persisted_messages] == [
        datetime(2026, 1, 1, 0, 0, second, tzinfo=UTC) for second in range(4)
    ]
    assert [_as_utc(message.updated_at) for message in persisted_messages] == [
        datetime(2026, 1, 1, 0, 0, second, tzinfo=UTC) for second in range(4)
    ]
    assert [message.turn_id for message in no_turn_messages] == [None, None]


async def _project_document_link(
    session: AsyncSession,
    *,
    project_id: object,
    document_id: object,
) -> ProjectDocument | None:
    return await session.scalar(
        select(ProjectDocument).where(
            ProjectDocument.project_id == project_id,
            ProjectDocument.document_id == document_id,
        )
    )


def _artifact_source_hashes(
    artifact: DocumentArtifact,
) -> tuple[str | None, str | None, str | None]:
    return (
        artifact.ocr_markdown_sha256,
        artifact.ocr_blocks_sha256,
        artifact.source_pdf_sha256,
    )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
