from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import update

import app.documents.ocr_source as ocr_source_module
from app.document_pipeline.state import (
    DocumentPipelineStateService,
    StatementPublicationSourceStaleError,
)
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.documents.alignment.reader import AlignmentUnavailableError
from app.documents.ocr_source import (
    clear_ocr_layout_source_cache,
    load_pdf_backed_ocr_layout_source,
)
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.selection.shards import ALIGNMENT_VERSION, SelectionAlignmentIndex
from tests.app.documents.ocr_source_test_support import seed_ocr_document
from tests.ocr_fixtures import canonical_ocr_block


@pytest.fixture(autouse=True)
def isolate_ocr_layout_source_cache():
    clear_ocr_layout_source_cache()
    try:
        yield
    finally:
        clear_ocr_layout_source_cache()


async def test_statement_and_rag_style_loads_reuse_cached_context_then_invalidate_source(
    session_factory,
) -> None:
    document_id = uuid4()
    await seed_ocr_document(session_factory, document_id=document_id)

    statement_load = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )
    rag_load = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )

    assert rag_load is statement_load
    assert rag_load.layout_context is statement_load.layout_context

    async with session_factory() as session:
        await session.execute(
            update(DocumentArtifact)
            .where(DocumentArtifact.document_id == document_id)
            .values(
                ocr_blocks_json=[[canonical_ocr_block("Replacement document text.")]],
                ocr_revision=DocumentArtifact.ocr_revision + 1,
            )
        )
        await session.commit()

    replacement = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )
    assert replacement is not statement_load
    assert replacement.layout_context is not statement_load.layout_context
    assert replacement.ocr_source.content.copy_blocks()[0][0]["content"] == (
        "Replacement document text."
    )


async def test_cached_layout_snapshot_cannot_bypass_statement_revision_fence(
    session_factory,
) -> None:
    document_id = uuid4()
    await seed_ocr_document(session_factory, document_id=document_id)
    cached = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )
    async with session_factory() as session:
        await session.execute(
            update(DocumentArtifact)
            .where(DocumentArtifact.document_id == document_id)
            .values(
                ocr_blocks_json=[[canonical_ocr_block("Replacement document text.")]],
                ocr_revision=DocumentArtifact.ocr_revision + 1,
            )
        )
        await session.commit()

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.statements_pending
        with pytest.raises(StatementPublicationSourceStaleError):
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                    {"statements": []}
                ),
                ocr_markdown=cached.ocr_source.content.markdown,
                expected_ocr_revision=cached.ocr_source.ocr_revision,
                expected_generation_id=document.pipeline_generation_id,
            )

    assert cached.ocr_source.content.markdown == "Document text."


async def test_dynamic_layout_cache_misses_when_persisted_alignment_appears(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    generation_id = uuid4()
    await seed_ocr_document(
        session_factory,
        document_id=document_id,
        pipeline_generation_id=generation_id,
    )
    dynamic = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )
    assert dynamic.alignment_mode == "dynamic"

    async with session_factory() as session:
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=ALIGNMENT_VERSION,
                pipeline_generation_id=generation_id,
                ocr_revision=1,
                alignment_json={},
            )
        )
        await session.commit()

    class PersistedAlignmentIndexReader:
        async def require_current_alignment_index(self, **_kwargs):
            return SelectionAlignmentIndex(lines=())

    monkeypatch.setattr(
        ocr_source_module,
        "AlignmentIndexReader",
        PersistedAlignmentIndexReader,
    )
    persisted = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )

    assert persisted.alignment_mode == "persisted"
    assert persisted is not dynamic
    assert persisted.layout_context is not dynamic.layout_context


async def test_layout_source_cache_evicts_least_recently_used_entry(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ocr_source_module, "_OCR_LAYOUT_SOURCE_CACHE_MAX_ENTRIES", 2)
    document_ids = [uuid4(), uuid4(), uuid4()]
    for document_id in document_ids:
        await seed_ocr_document(session_factory, document_id=document_id)

    first = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_ids[0],
    )
    second = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_ids[1],
    )
    refreshed_first = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_ids[0],
    )
    await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_ids[2],
    )

    retained_first = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_ids[0],
    )
    rebuilt_second = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_ids[1],
    )

    assert refreshed_first is first
    assert retained_first is first
    assert retained_first.layout_context is first.layout_context
    assert rebuilt_second is not second
    assert rebuilt_second.layout_context is not second.layout_context


async def test_persisted_layout_cache_invalidates_alignment_version_and_generation(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    generation_id = uuid4()
    await seed_ocr_document(
        session_factory,
        document_id=document_id,
        pipeline_generation_id=generation_id,
    )
    async with session_factory() as session:
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=ALIGNMENT_VERSION,
                pipeline_generation_id=generation_id,
                ocr_revision=1,
                alignment_json={},
            )
        )
        await session.commit()

    persisted_available = True

    class ControlledAlignmentIndexReader:
        async def require_current_alignment_index(self, **_kwargs):
            if persisted_available:
                return SelectionAlignmentIndex(lines=())
            raise AlignmentUnavailableError(
                requested_page_indices=[0],
                missing_page_indices=[],
                stale_page_indices=[0],
            )

    monkeypatch.setattr(
        ocr_source_module,
        "AlignmentIndexReader",
        ControlledAlignmentIndexReader,
    )
    persisted = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )
    assert persisted.alignment_mode == "persisted"

    persisted_available = False
    async with session_factory() as session:
        await session.execute(
            update(DocumentAlignmentPage)
            .where(DocumentAlignmentPage.document_id == document_id)
            .values(alignment_version=ALIGNMENT_VERSION - 1)
        )
        await session.commit()
    stale_version = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )
    assert stale_version.alignment_mode == "dynamic"
    assert stale_version.layout_context is not persisted.layout_context

    persisted_available = True
    async with session_factory() as session:
        await session.execute(
            update(DocumentAlignmentPage)
            .where(DocumentAlignmentPage.document_id == document_id)
            .values(
                alignment_version=ALIGNMENT_VERSION,
                pipeline_generation_id=generation_id,
            )
        )
        await session.commit()
    restored = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )
    assert restored.alignment_mode == "persisted"
    assert restored.layout_context is not persisted.layout_context

    persisted_available = False
    async with session_factory() as session:
        await session.execute(
            update(DocumentAlignmentPage)
            .where(DocumentAlignmentPage.document_id == document_id)
            .values(pipeline_generation_id=uuid4())
        )
        await session.commit()
    stale_source = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )
    assert stale_source.alignment_mode == "dynamic"
    assert stale_source.layout_context is not restored.layout_context


async def test_persisted_layout_cache_invalidates_alignment_publication(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    generation_id = uuid4()
    await seed_ocr_document(
        session_factory,
        document_id=document_id,
        pipeline_generation_id=generation_id,
    )
    async with session_factory() as session:
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=ALIGNMENT_VERSION,
                pipeline_generation_id=generation_id,
                ocr_revision=1,
                alignment_json={},
            )
        )
        await session.commit()

    class PersistedAlignmentIndexReader:
        async def require_current_alignment_index(self, **_kwargs):
            return SelectionAlignmentIndex(lines=())

    monkeypatch.setattr(
        ocr_source_module,
        "AlignmentIndexReader",
        PersistedAlignmentIndexReader,
    )
    first = await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_id
    )

    async with session_factory() as session:
        await session.execute(
            update(DocumentAlignmentPage)
            .where(DocumentAlignmentPage.document_id == document_id)
            .values(alignment_build_id=uuid4())
        )
        await session.commit()

    republished = await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_id
    )
    assert republished is not first
    assert republished.layout_context is not first.layout_context
