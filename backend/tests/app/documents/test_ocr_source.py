from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import InvalidRequestError

import app.documents.ocr_source as ocr_source_module
from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.alignment.reader import (
    AlignmentInvariantError,
    AlignmentUnavailableError,
)
from app.documents.repositories.artifacts import (
    DocumentPdfLineIndexInvariantError,
    DocumentPdfLineIndexStaleError,
    DocumentPdfLineIndexUnavailableError,
)
from app.documents.ocr_source import (
    build_pdf_backed_ocr_layout_source,
    clear_ocr_layout_source_cache,
    load_document_ocr_source,
    load_pdf_backed_ocr_layout_source,
)
from app.documents.models import DocumentArtifact
from app.documents.repositories.documents import DocumentsRepository
from doc_processing.layout.artifacts.ocr_blocks import OcrBlocksPayload
from doc_processing.layout.artifacts.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    build_pdf_line_index,
)
from doc_processing.selection.shards import SelectionAlignmentIndex
from tests.app.documents.ocr_source_test_support import (
    provider_rejected_persisted_blocks,
    seed_ocr_document,
)
from tests.app.factories import default_ocr_source_pdf
from tests.ocr_fixtures import canonical_ocr_block


@pytest.fixture(autouse=True)
def isolate_ocr_layout_source_cache():
    clear_ocr_layout_source_cache()
    try:
        yield
    finally:
        clear_ocr_layout_source_cache()


async def test_load_document_ocr_source_carries_generation_and_canonical_content(
    session_factory,
) -> None:
    document_id = uuid4()
    source_pdf = default_ocr_source_pdf()
    blocks: OcrBlocksPayload = [[canonical_ocr_block("Theorem 1.", index=1)], []]
    await seed_ocr_document(
        session_factory,
        document_id=document_id,
        source_pdf=source_pdf,
        markdown="Theorem 1.",
        blocks=blocks,
    )

    async with session_factory() as session:
        source = await load_document_ocr_source(session, document_id=document_id)

    assert source.document_id == document_id
    assert source.content.markdown == "Theorem 1."
    assert source.content.copy_blocks() == blocks
    assert source.content.page_count == 2
    assert source.content.block_count == 1
    assert source.source_pdf_byte_count == len(source_pdf)
    assert isinstance(source.pipeline_generation_id, UUID)
    assert source.pdf_line_index == build_pdf_line_index(source_pdf)

    copied_blocks = source.content.copy_blocks()
    copied_blocks[0][0]["content"] = "mutated"

    assert source.content.copy_blocks() == blocks


async def test_downstream_ocr_source_projection_raises_on_source_pdf_load(
    session_factory,
) -> None:
    document_id = uuid4()
    source_pdf = default_ocr_source_pdf()
    await seed_ocr_document(
        session_factory,
        document_id=document_id,
        source_pdf=source_pdf,
    )

    async with session_factory() as session:
        row = await DocumentsRepository(session).get_for_ocr_source_load(document_id)
        assert row is not None
        document = row.document
        assert document.artifact is not None
        with pytest.raises(InvalidRequestError, match="raiseload"):
            _ = document.artifact.source_pdf

    async with session_factory() as session:
        source = await load_document_ocr_source(session, document_id=document_id)

    assert source.source_pdf_byte_count == len(source_pdf)
    assert not hasattr(source, "source_pdf")


async def test_pdf_backed_layout_source_uses_hydrated_canonical_content(
    session_factory,
) -> None:
    document_id = uuid4()
    blocks: OcrBlocksPayload = [[canonical_ocr_block("Document text.")]]
    await seed_ocr_document(
        session_factory,
        document_id=document_id,
        blocks=blocks,
    )
    async with session_factory() as session:
        source = await load_document_ocr_source(session, document_id=document_id)

    layout_source = build_pdf_backed_ocr_layout_source(source)

    assert layout_source.ocr_source.content.markdown == "Document text."
    assert layout_source.ocr_source.content.page_count == 1
    assert layout_source.ocr_source.content.block_count == 1
    assert layout_source.layout_context.bbox_index is not None
    assert [
        block["content"] for block in layout_source.layout_context.bbox_index["blocks"]
    ] == ["Document text."]
    assert layout_source.alignment_mode == "dynamic"
    assert layout_source.alignment_fallback_reason is None


async def test_layout_source_selects_complete_persisted_alignment(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    await seed_ocr_document(session_factory, document_id=document_id)

    class FakeAlignmentIndexReader:
        async def require_current_alignment_index(
            self,
            **_kwargs,
        ) -> SelectionAlignmentIndex:
            return SelectionAlignmentIndex(lines=())

    monkeypatch.setattr(
        ocr_source_module,
        "AlignmentIndexReader",
        FakeAlignmentIndexReader,
    )

    layout_source = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )

    assert layout_source.alignment_mode == "persisted"
    assert layout_source.alignment_fallback_reason is None


@pytest.mark.parametrize(
    ("missing_pages", "stale_pages"),
    [([1], []), ([], [1])],
)
async def test_layout_source_uses_all_or_none_dynamic_alignment_fallback(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
    missing_pages: list[int],
    stale_pages: list[int],
) -> None:
    document_id = uuid4()
    await seed_ocr_document(session_factory, document_id=document_id)

    class UnavailableAlignmentIndexReader:
        async def require_current_alignment_index(self, **_kwargs):
            raise AlignmentUnavailableError(
                requested_page_indices=[0, 1],
                missing_page_indices=missing_pages,
                stale_page_indices=stale_pages,
            )

    monkeypatch.setattr(
        ocr_source_module,
        "AlignmentIndexReader",
        UnavailableAlignmentIndexReader,
    )

    layout_source = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )

    assert layout_source.alignment_mode == "dynamic"
    assert layout_source.alignment_fallback_reason == "alignment_unavailable"


async def test_layout_source_propagates_current_alignment_invariant_errors(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    await seed_ocr_document(session_factory, document_id=document_id)

    class InvalidAlignmentIndexReader:
        async def require_current_alignment_index(self, **_kwargs):
            raise AlignmentInvariantError("malformed current alignment")

    monkeypatch.setattr(
        ocr_source_module,
        "AlignmentIndexReader",
        InvalidAlignmentIndexReader,
    )

    with pytest.raises(AlignmentInvariantError, match="malformed current alignment"):
        await load_pdf_backed_ocr_layout_source(
            session_factory,
            document_id=document_id,
        )


async def test_document_ocr_source_preserves_pages_without_retained_blocks(
    session_factory,
) -> None:
    document_id = uuid4()
    await seed_ocr_document(
        session_factory,
        document_id=document_id,
        blocks=[[]],
    )

    async with session_factory() as session:
        source = await load_document_ocr_source(session, document_id=document_id)

    assert source.content.copy_blocks() == [[]]
    assert source.content.page_count == 1
    assert source.content.block_count == 0


async def test_document_ocr_source_mechanically_hydrates_canonical_persisted_blocks(
    session_factory,
) -> None:
    document_id = uuid4()
    blocks = provider_rejected_persisted_blocks("Document text.")
    await seed_ocr_document(
        session_factory,
        document_id=document_id,
        blocks=blocks,
    )

    async with session_factory() as session:
        source = await load_document_ocr_source(session, document_id=document_id)

    assert source.content.copy_blocks() == blocks


async def test_load_document_ocr_source_missing_document_raises_pipeline_missing(
    session_factory,
) -> None:
    async with session_factory() as session:
        with pytest.raises(DocumentPipelineDocumentMissing):
            await load_document_ocr_source(session, document_id=uuid4())


async def test_load_document_ocr_source_requires_one_time_ocr_repair_for_old_row(
    session_factory,
) -> None:
    document_id = uuid4()
    await seed_ocr_document(
        session_factory,
        document_id=document_id,
        include_pdf_line_index=False,
    )

    async with session_factory() as session:
        with pytest.raises(DocumentPdfLineIndexUnavailableError, match="retry OCR"):
            await load_document_ocr_source(session, document_id=document_id)


async def test_load_document_ocr_source_rejects_stale_pdf_line_index(
    session_factory,
) -> None:
    document_id = uuid4()
    await seed_ocr_document(
        session_factory,
        document_id=document_id,
        pdf_line_index_version=PDF_LINE_INDEX_VERSION + 1,
    )

    async with session_factory() as session:
        with pytest.raises(DocumentPdfLineIndexStaleError):
            await load_document_ocr_source(session, document_id=document_id)


async def test_load_document_ocr_source_rejects_partial_pdf_line_index_metadata(
    session_factory,
) -> None:
    document_id = uuid4()
    await seed_ocr_document(session_factory, document_id=document_id)
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.pdf_line_index_version = None
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(DocumentPdfLineIndexInvariantError, match="partially"):
            await load_document_ocr_source(session, document_id=document_id)
