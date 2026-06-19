from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.documents.alignment.sources import AlignmentSourceOcrNotReadyError
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.documents.repositories.documents import DocumentsRepository
from app.ingestion.models import ExtractionPipelineConfigRecord
from app.projects.models import ProjectDocument
from app.statement_index.models import DocumentStatement
from doc_processing.layout.bbox_index import OcrBlocksPayload
from doc_processing.selection.source_hashes import AlignmentSourceSnapshot
from tests.app.factories import (
    AppTestFactory,
    partial_non_alignment_ocr_blocks_json,
    partial_non_alignment_ocr_source_pdf,
)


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


async def test_app_factory_add_artifact_sets_fields_and_hashes(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id = await app_factory.create_document()
    ocr_blocks = _ocr_blocks_payload("OCR text")

    await app_factory.add_artifact(
        document_id,
        source_pdf=b"%PDF-1.4",
        ocr_markdown="OCR text",
        ocr_blocks_json=ocr_blocks,
        rag_manifest_json={"chunk_count": 1},
    )

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)

    assert artifact is not None
    assert artifact.source_pdf == b"%PDF-1.4"
    assert artifact.ocr_markdown == "OCR text"
    assert artifact.ocr_blocks_json == ocr_blocks
    assert artifact.rag_manifest_json == {"chunk_count": 1}
    assert artifact.source_pdf_sha256 is not None
    assert artifact.ocr_markdown_sha256 is not None
    assert artifact.ocr_blocks_sha256 is not None


async def test_app_factory_add_artifact_preserves_omitted_fields(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id = await app_factory.create_document()
    ocr_blocks = _ocr_blocks_payload("old")
    rag_manifest = {"chunk_count": 1}
    await app_factory.add_artifact(
        document_id,
        source_pdf=b"%PDF-1.4",
        ocr_markdown="old",
        ocr_blocks_json=ocr_blocks,
        rag_manifest_json=rag_manifest,
    )

    await app_factory.add_artifact(document_id, ocr_markdown="new")

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)

    assert artifact is not None
    assert artifact.source_pdf == b"%PDF-1.4"
    assert artifact.ocr_markdown == "new"
    assert artifact.ocr_blocks_json == ocr_blocks
    assert artifact.rag_manifest_json == rag_manifest
    assert artifact.source_pdf_sha256 is not None
    assert artifact.ocr_markdown_sha256 is not None
    assert artifact.ocr_blocks_sha256 is not None


async def test_app_factory_add_artifact_explicit_none_clears_field_and_hash(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id = await app_factory.create_document()
    await app_factory.add_artifact(
        document_id,
        source_pdf=b"%PDF-1.4",
        ocr_markdown="OCR text",
        ocr_blocks_json=[],
    )

    await app_factory.add_artifact(document_id, source_pdf=None)

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)

    assert artifact is not None
    assert artifact.source_pdf is None
    assert artifact.source_pdf_sha256 is None
    assert artifact.ocr_markdown == "OCR text"
    assert artifact.ocr_markdown_sha256 is not None
    assert artifact.ocr_blocks_json == []
    assert artifact.ocr_blocks_sha256 is not None


async def test_app_factory_create_project_with_ocr_document_creates_partial_artifact(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document()

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        link = await session.scalar(
            select(ProjectDocument).where(
                ProjectDocument.project_id == project_id,
                ProjectDocument.document_id == document_id,
            )
        )

    assert document is not None
    assert document.status == DocumentStatus.ocr_ready
    assert link is not None
    assert artifact is not None
    assert artifact.ocr_markdown == "line 1\nline 2\nline 3\nline 4\n"
    assert artifact.source_pdf == partial_non_alignment_ocr_source_pdf()
    assert artifact.ocr_blocks_json == partial_non_alignment_ocr_blocks_json()
    assert artifact.source_pdf_sha256 is not None
    assert artifact.ocr_markdown_sha256 is not None
    assert artifact.ocr_blocks_sha256 is not None


async def test_app_factory_add_project_document_creates_partial_artifact(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id = await app_factory.create_project()

    document_id = await app_factory.add_project_document(project_id, title="Added")

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        link = await session.scalar(
            select(ProjectDocument).where(
                ProjectDocument.project_id == project_id,
                ProjectDocument.document_id == document_id,
            )
        )

    assert document is not None
    assert document.title == "Added"
    assert document.status == DocumentStatus.ocr_ready
    assert link is not None
    assert artifact is not None
    assert artifact.ocr_markdown == "OCR text for Added"
    assert artifact.source_pdf == partial_non_alignment_ocr_source_pdf()
    assert artifact.ocr_blocks_json == partial_non_alignment_ocr_blocks_json()
    assert artifact.source_pdf_sha256 is not None
    assert artifact.ocr_markdown_sha256 is not None
    assert artifact.ocr_blocks_sha256 is not None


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

        with pytest.raises(AlignmentSourceOcrNotReadyError, match="retained OCR"):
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
        markdown_text=artifact.ocr_markdown,
        ocr_blocks=artifact.ocr_blocks_json,
        source_pdf=artifact.source_pdf,
    )
    assert artifact.ocr_markdown_sha256 == source.source_hashes.ocr_markdown_sha256
    assert artifact.ocr_blocks_sha256 == source.source_hashes.ocr_blocks_sha256
    assert artifact.source_pdf_sha256 == source.source_hashes.source_pdf_sha256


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
    assert source.markdown_text == "Project mapped markdown."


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


async def test_app_factory_extraction_config_helpers_preserve_handoff_fields(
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
        record = await session.get(ExtractionPipelineConfigRecord, config_id)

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


async def test_app_factory_environment_config_does_not_store_api_key(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id = await app_factory.create_document()

    config_id = await app_factory.env_backed_extraction_config_record(
        document_id=document_id,
        api_key="env-secret",
        model="env-model",
    )

    async with session_factory() as session:
        record = await session.get(ExtractionPipelineConfigRecord, config_id)

    assert record is not None
    assert record.source == "environment"
    assert record.api_key is None
    assert record.model == "env-model"


async def test_app_factory_expired_and_consumed_extraction_config_helpers(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id = await app_factory.create_document()
    consumed_at = datetime(2026, 6, 15, 13, 0, tzinfo=UTC)

    expired_id = await app_factory.expired_extraction_config_record(
        document_id=document_id
    )
    consumed_id = await app_factory.consumed_extraction_config_record(
        document_id=document_id,
        consumed_at=consumed_at,
    )

    async with session_factory() as session:
        expired = await session.get(ExtractionPipelineConfigRecord, expired_id)
        consumed = await session.get(ExtractionPipelineConfigRecord, consumed_id)

    assert expired is not None
    assert _as_utc(expired.expires_at) < datetime.now(UTC)
    assert expired.consumed_at is None
    assert consumed is not None
    assert consumed.consumed_at is not None
    assert _as_utc(consumed.consumed_at) == consumed_at


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
