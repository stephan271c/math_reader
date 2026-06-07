from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.projects.models import ProjectDocument
from tests.app.factories import AppTestFactory


async def test_app_factory_add_artifact_sets_fields_and_hashes(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id = await app_factory.create_document()

    await app_factory.add_artifact(
        document_id,
        source_pdf=b"%PDF-1.4",
        ocr_markdown="OCR text",
        ocr_blocks_json=[{"page": 1, "lines": ["OCR text"]}],
        rag_manifest_json={"chunk_count": 1},
    )

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)

    assert artifact is not None
    assert artifact.source_pdf == b"%PDF-1.4"
    assert artifact.ocr_markdown == "OCR text"
    assert artifact.ocr_blocks_json == [{"page": 1, "lines": ["OCR text"]}]
    assert artifact.rag_manifest_json == {"chunk_count": 1}
    assert artifact.source_pdf_sha256 is not None
    assert artifact.ocr_markdown_sha256 is not None
    assert artifact.ocr_blocks_sha256 is not None


async def test_app_factory_add_artifact_preserves_omitted_fields(
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id = await app_factory.create_document()
    ocr_blocks = [{"page": 1, "lines": ["old"]}]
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


async def test_app_factory_create_project_with_ocr_document_creates_link_and_artifact(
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
    assert artifact.ocr_blocks_json == []
    assert artifact.ocr_markdown_sha256 is not None
    assert artifact.ocr_blocks_sha256 is not None


async def test_app_factory_add_project_document_creates_link_and_optional_artifact(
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
    assert artifact.ocr_blocks_json == []
    assert artifact.ocr_markdown_sha256 is not None
    assert artifact.ocr_blocks_sha256 is not None
