from __future__ import annotations

import asyncio
from uuid import uuid4

from sqlalchemy import select

from app.core.config import get_settings
from app.document_pipeline.state import DocumentPipelineStateService
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.ingestion.ocr import DocumentOcrService
from app.observability.pipeline import PipelineTaskOutcome
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from tests.app.factories import default_ocr_source_pdf
from tests.app.ingestion.document_ocr.scenarios import (
    _event_by_type,
    _events_for_document,
    _FakeProvider,
    _PausedParseProvider,
    _SuccessfulAlignmentIndexRebuilder,
)
from tests.ocr_fixtures import canonical_ocr_payload


async def test_document_ocr_service_clears_stale_statement_index(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()
    async with session_factory() as session:
        payload = {
            "statements": [
                {
                    "index": 0,
                    "type": "Lemma",
                    "author_label": "1",
                    "system_number": "1",
                    "statement": "Stale statement.",
                }
            ]
        }
        artifact = await session.get(DocumentArtifact, document_id)
        document = await session.get(Document, document_id)
        assert artifact is not None
        assert document is not None
        generation_id = document.pipeline_generation_id
        artifact.rag_manifest_json = {"chunk_count": 1}
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="chunk_001",
                text="Stale chunk.",
                search_text="stale chunk",
            )
        )
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                payload
            ),
            ocr_markdown=artifact.ocr_markdown or "",
        )
        await session.commit()

    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexRebuilder",
        _SuccessfulAlignmentIndexRebuilder,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
        settings=get_settings(),
    )

    await service.process_document(
        document_id,
        expected_generation_id=generation_id,
    )

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        assert artifact.rag_manifest_json is None
        statement = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id
            )
        )
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        assert statement is None
        assert chunk is None


async def test_document_ocr_service_suppresses_stale_source_publication(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(
        source_pdf=b"%PDF-1.4 fake",
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        generation_id = document.pipeline_generation_id
    provider = _PausedParseProvider()
    processing = asyncio.create_task(
        DocumentOcrService(
            session_factory,
            provider=provider,
            settings=get_settings().model_copy(
                update={"diagnostic_event_persistence_enabled": True}
            ),
        ).process_document(
            document_id,
            expected_generation_id=generation_id,
        )
    )
    await provider.parse_started.wait()

    replacement_pdf = default_ocr_source_pdf()
    replacement_blocks = canonical_ocr_payload("Newer OCR", index=9)
    async with session_factory() as session:
        state = DocumentPipelineStateService(session)
        replacement_generation_id = await state.begin_fresh_pipeline_generation(
            document_id
        )
        await state.update_status(
            document_id,
            DocumentStatus.ocr_pending,
            expected_generation_id=replacement_generation_id,
        )
        await session.commit()
    await app_factory.add_artifact(
        document_id,
        source_pdf=replacement_pdf,
        ocr_markdown="# Newer OCR",
        ocr_blocks_json=replacement_blocks,
        rag_manifest_json={"revision": "newer"},
    )
    provider.resume_parse.set()

    assert await processing is PipelineTaskOutcome.SKIPPED_STALE_GENERATION
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        alignment_pages = list(
            (
                await session.scalars(
                    select(DocumentAlignmentPage).where(
                        DocumentAlignmentPage.document_id == document_id
                    )
                )
            ).all()
        )

    assert document is not None
    assert artifact is not None
    assert document.status == DocumentStatus.ocr_pending
    assert artifact.source_pdf == replacement_pdf
    assert artifact.ocr_markdown == "# Newer OCR"
    assert artifact.ocr_blocks_json == replacement_blocks
    assert artifact.rag_manifest_json == {"revision": "newer"}
    assert alignment_pages == []
    storage_event = await _event_by_type(
        session_factory,
        document_id,
        "document_pipeline.ocr.storage.skipped",
    )
    assert storage_event.payload_json["stale_generation"] is True


async def test_document_ocr_service_suppresses_publication_after_source_removal(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(
        source_pdf=b"%PDF-1.4 fake",
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        stale_generation_id = document.pipeline_generation_id

    provider = _PausedParseProvider()
    processing = asyncio.create_task(
        DocumentOcrService(
            session_factory,
            provider=provider,
            settings=get_settings(),
        ).process_document(
            document_id,
            expected_generation_id=stale_generation_id,
        )
    )
    await asyncio.wait_for(provider.parse_started.wait(), timeout=5)

    async with session_factory() as session:
        state = DocumentPipelineStateService(session)
        replacement_generation_id = await state.begin_fresh_pipeline_generation(
            document_id
        )
        artifact = await session.get(DocumentArtifact, document_id)
        document = await session.get(Document, document_id)
        assert artifact is not None
        assert document is not None
        artifact.source_pdf = None
        artifact.ocr_markdown = None
        artifact.ocr_blocks_json = None
        artifact.rag_manifest_json = None
        document.status = DocumentStatus.uploaded
        await session.commit()

    provider.resume_parse.set()
    assert (
        await asyncio.wait_for(processing, timeout=5)
        is PipelineTaskOutcome.SKIPPED_STALE_GENERATION
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        pages = list(
            await session.scalars(
                select(DocumentAlignmentPage).where(
                    DocumentAlignmentPage.document_id == document_id
                )
            )
        )
    assert document is not None
    assert artifact is not None
    assert document.pipeline_generation_id == replacement_generation_id
    assert document.status == DocumentStatus.uploaded
    assert artifact.source_pdf is None
    assert artifact.ocr_markdown is None
    assert artifact.ocr_blocks_json is None
    assert pages == []


async def test_document_ocr_service_skips_missing_document_without_events(
    session_factory,
) -> None:
    document_id = uuid4()

    outcome = await DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
        settings=get_settings(),
    ).process_document(
        document_id,
        expected_generation_id=uuid4(),
    )

    assert outcome == PipelineTaskOutcome.SKIPPED
    assert await _events_for_document(session_factory, document_id) == []
