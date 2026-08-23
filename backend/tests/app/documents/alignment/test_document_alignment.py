"""Generation-owned alignment source and repository tests."""

from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import event
from sqlalchemy.exc import InvalidRequestError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.db.models  # noqa: F401
from app.documents.alignment.reader import AlignmentIndexReader
from app.documents.alignment.sources import (
    AlignmentSourceInvariantError,
    AlignmentReadSource,
    AlignmentSourceOcrNotReadyError,
    PageAlignmentSummaryReadSource,
    alignment_read_source_from_document,
    page_alignment_summary_read_source_from_document,
)
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.documents.repositories.documents import DocumentsRepository
from doc_processing.layout.artifacts.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    build_pdf_line_index,
)
from tests.alignment_fixtures import alignment_source_fixture
from tests.app.documents.alignment.factories import valid_pdf_line_index


def test_alignment_read_sources_require_uuid_generation() -> None:
    with pytest.raises(TypeError, match="pipeline_generation_id"):
        AlignmentReadSource(
            ocr_revision=0,
            document_id=uuid4(),
            pipeline_generation_id="stale",  # type: ignore[arg-type]
            ocr_markdown="Mapped markdown.",
            pdf_line_index=valid_pdf_line_index(),
        )
    with pytest.raises(TypeError, match="pipeline_generation_id"):
        PageAlignmentSummaryReadSource(
            ocr_revision=0,
            document_id=uuid4(),
            pipeline_generation_id="stale",  # type: ignore[arg-type]
        )


async def test_empty_page_request_needs_no_artifact(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = AlignmentReadSource(
        ocr_revision=0,
        document_id=uuid4(),
        pipeline_generation_id=uuid4(),
        ocr_markdown="Mapped markdown.",
        pdf_line_index=valid_pdf_line_index(),
    )
    async with session_factory() as session:
        assert (
            await AlignmentIndexReader().get_current_page_shards(
                source=source, page_indices=set(), session=session
            )
            == []
        )


def test_read_sources_require_loaded_artifact_and_markdown() -> None:
    document = Document(
        id=uuid4(),
        pipeline_generation_id=uuid4(),
        title="Source",
        original_filename="source.pdf",
        file_size=3,
        checksum_sha256="a" * 64,
        status=DocumentStatus.ocr_ready,
    )
    document.artifact = None
    with pytest.raises(AlignmentSourceOcrNotReadyError):
        alignment_read_source_from_document(document)
    with pytest.raises(AlignmentSourceOcrNotReadyError):
        page_alignment_summary_read_source_from_document(document)

    document.artifact = DocumentArtifact(
        ocr_markdown="",
        ocr_revision=0,
        pdf_line_index_json=valid_pdf_line_index().to_payload(),
        pdf_line_index_version=PDF_LINE_INDEX_VERSION,
    )
    with pytest.raises(AlignmentSourceOcrNotReadyError):
        alignment_read_source_from_document(document)


async def test_repository_read_sources_use_generation_without_hashing_payloads(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fixture = alignment_source_fixture("Mapped markdown.")
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=uuid4(),
            title="Read source",
            original_filename="read-source.pdf",
            file_size=len(fixture.source_pdf),
            checksum_sha256="b" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        artifact = DocumentArtifact(
            document_id=document.id,
            source_pdf=fixture.source_pdf,
            ocr_markdown=fixture.markdown_text,
            ocr_blocks_json=fixture.ocr_blocks,
            pdf_line_index_json=build_pdf_line_index(fixture.source_pdf).to_payload(),
            pdf_line_index_version=PDF_LINE_INDEX_VERSION,
        )
        session.add(artifact)
        document_id = document.id
        generation_id = document.pipeline_generation_id
        await session.commit()

    async with session_factory() as session:
        read_source = await DocumentsRepository(session).get_alignment_read_source(
            document_id
        )
        summary_source = await DocumentsRepository(
            session
        ).get_page_alignment_summary_read_source(document_id)

    assert read_source is not None
    assert read_source.pipeline_generation_id == generation_id
    assert read_source.ocr_revision == 0
    assert read_source.ocr_markdown == fixture.markdown_text
    assert summary_source is not None
    assert summary_source.pipeline_generation_id == generation_id
    assert summary_source.ocr_revision == 0


async def test_repository_build_source_carries_generation_and_versions(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fixture = alignment_source_fixture("Mapped markdown.")
    line_index = build_pdf_line_index(fixture.source_pdf)
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=uuid4(),
            title="Build source",
            original_filename="build-source.pdf",
            file_size=len(fixture.source_pdf),
            checksum_sha256="c" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                source_pdf=fixture.source_pdf,
                ocr_markdown=fixture.markdown_text,
                ocr_blocks_json=fixture.ocr_blocks,
                pdf_line_index_json=line_index.to_payload(),
                pdf_line_index_version=PDF_LINE_INDEX_VERSION,
            )
        )
        document_id = document.id
        generation_id = document.pipeline_generation_id
        await session.commit()

    async with session_factory() as session:
        source = await DocumentsRepository(session).get_alignment_page_build_source(
            document_id
        )

    assert source is not None
    assert source.source.pipeline_generation_id == generation_id
    assert source.ocr_revision == 0
    assert source.source.content.markdown == fixture.markdown_text
    assert source.pdf_line_index == line_index


async def test_repository_build_source_does_not_select_source_pdf(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fixture = alignment_source_fixture("Mapped markdown.")
    line_index = build_pdf_line_index(fixture.source_pdf)
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=uuid4(),
            title="Narrow build source",
            original_filename="narrow-build-source.pdf",
            file_size=len(fixture.source_pdf),
            checksum_sha256="9" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                source_pdf=fixture.source_pdf,
                ocr_markdown=fixture.markdown_text,
                ocr_blocks_json=fixture.ocr_blocks,
                pdf_line_index_json=line_index.to_payload(),
                pdf_line_index_version=PDF_LINE_INDEX_VERSION,
            )
        )
        await session.commit()
        document_id = document.id

    selected_source_pdf: list[str] = []
    engine = session_factory.kw["bind"]

    def capture_sql(conn, cursor, statement, parameters, context, executemany):
        del conn, cursor, parameters, context, executemany
        normalized = " ".join(statement.lower().split())
        if normalized.startswith("select") and "source_pdf" in normalized:
            selected_source_pdf.append(statement)

    event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
    try:
        async with session_factory() as session:
            source = await DocumentsRepository(session).get_alignment_page_build_source(
                document_id
            )
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)

    assert source is not None
    assert source.pdf_line_index == line_index
    assert selected_source_pdf == []


async def test_repository_alignment_sources_return_none_for_missing_document(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repository = DocumentsRepository(session)
        assert await repository.get_alignment_read_source(uuid4()) is None
        assert await repository.get_alignment_page_build_source(uuid4()) is None
        assert await repository.get_page_alignment_summary_read_source(uuid4()) is None


async def test_repository_alignment_sources_reject_missing_artifact(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Missing artifact",
            original_filename="missing.pdf",
            file_size=3,
            checksum_sha256="d" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.commit()
        document_id = document.id

    async with session_factory() as session:
        repository = DocumentsRepository(session)
        with pytest.raises(AlignmentSourceOcrNotReadyError):
            await repository.get_alignment_read_source(document_id)
        with pytest.raises(AlignmentSourceOcrNotReadyError):
            await repository.get_alignment_page_build_source(document_id)
        with pytest.raises(AlignmentSourceOcrNotReadyError):
            await repository.get_page_alignment_summary_read_source(document_id)


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("ocr_markdown", None),
        ("ocr_markdown", "   "),
        ("ocr_blocks_json", None),
        ("ocr_blocks_json", []),
    ],
)
async def test_repository_build_source_rejects_incomplete_ocr_bundle(
    session_factory: async_sessionmaker[AsyncSession],
    field_name: str,
    invalid_value: object,
) -> None:
    fixture = alignment_source_fixture("Mapped markdown.")
    line_index = build_pdf_line_index(fixture.source_pdf)
    artifact_values = {
        "ocr_markdown": fixture.markdown_text,
        "ocr_blocks_json": fixture.ocr_blocks,
    }
    artifact_values[field_name] = invalid_value
    async with session_factory() as session:
        document = Document(
            title="Incomplete OCR",
            original_filename="incomplete.pdf",
            file_size=len(fixture.source_pdf),
            checksum_sha256="e" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                ocr_revision=0,
                pdf_line_index_json=line_index.to_payload(),
                pdf_line_index_version=PDF_LINE_INDEX_VERSION,
                **artifact_values,
            )
        )
        await session.commit()
        document_id = document.id

    async with session_factory() as session:
        with pytest.raises(AlignmentSourceOcrNotReadyError):
            await DocumentsRepository(session).get_alignment_page_build_source(
                document_id
            )


async def test_alignment_source_projection_fails_fast_without_loaded_revision(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fixture = alignment_source_fixture("Mapped markdown.")
    async with session_factory() as session:
        document = Document(
            title="Exact projection",
            original_filename="projection.pdf",
            file_size=len(fixture.source_pdf),
            checksum_sha256="f" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                ocr_revision=0,
                ocr_markdown=fixture.markdown_text,
            )
        )
        await session.commit()
        document_id = document.id

    async with session_factory() as session:
        document = await DocumentsRepository(
            session
        )._get_alignment_source_with_artifact_fields(
            document_id,
            DocumentArtifact.ocr_markdown,
        )
        assert document is not None
        with pytest.raises(InvalidRequestError, match="Document.title"):
            _ = document.title
        assert document.artifact is not None
        with pytest.raises(InvalidRequestError, match="DocumentArtifact.source_pdf"):
            _ = document.artifact.source_pdf
        with pytest.raises(AlignmentSourceInvariantError, match="ocr_revision"):
            alignment_read_source_from_document(document)

    async with session_factory() as session:
        document = await DocumentsRepository(
            session
        )._get_alignment_source_with_artifact_fields(
            document_id,
            DocumentArtifact.ocr_revision,
        )
        assert document is not None
        with pytest.raises(AlignmentSourceInvariantError, match="ocr_markdown"):
            alignment_read_source_from_document(document)
