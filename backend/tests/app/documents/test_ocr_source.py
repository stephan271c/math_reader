from __future__ import annotations

from typing import cast
from uuid import UUID, uuid4

import pytest
from sqlalchemy import null, update
from sqlalchemy.exc import InvalidRequestError

import doc_processing.layout.ocr_content as ocr_content_module
import doc_processing.layout.layout_regions as layout_regions_module
import app.documents.ocr_source as ocr_source_module
from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.alignment.service import (
    AlignmentInvariantError,
    AlignmentUnavailableError,
)
from app.documents.repositories.artifacts import (
    DocumentPdfLineIndexInvariantError,
    DocumentPdfLineIndexStaleError,
    DocumentPdfLineIndexUnavailableError,
)
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.documents.repositories.documents import DocumentsRepository
from app.documents.ocr_source import (
    build_pdf_backed_ocr_layout_source,
    load_document_ocr_source,
    load_pdf_backed_ocr_layout_source,
)
from doc_processing.layout.bbox_index import (
    OcrBlocksPayload,
)
from doc_processing.layout.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    build_pdf_line_index,
)
from doc_processing.selection.shards import SelectionAlignmentIndex
from tests.app.factories import default_ocr_source_pdf
from tests.ocr_fixtures import canonical_ocr_block


async def test_load_document_ocr_source_carries_canonical_content_and_hashes(
    session_factory,
) -> None:
    document_id = uuid4()
    source_pdf = default_ocr_source_pdf()
    blocks: OcrBlocksPayload = [[canonical_ocr_block("Theorem 1.", index=1)], []]
    await _seed_document(
        session_factory,
        document_id=document_id,
        source_pdf=source_pdf,
        markdown="Theorem 1.",
        blocks=blocks,
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
    )

    async with session_factory() as session:
        source = await load_document_ocr_source(session, document_id=document_id)

    assert source.document_id == document_id
    assert source.content.markdown == "Theorem 1."
    assert source.content.copy_blocks() == blocks
    assert source.content.page_count == 2
    assert source.content.block_count == 1
    assert source.source_pdf_byte_count == len(source_pdf)
    assert source.ocr_markdown_sha256 == "a" * 64
    assert source.ocr_blocks_sha256 == "b" * 64
    assert source.source_pdf_sha256 == "c" * 64
    assert source.pdf_line_index == build_pdf_line_index(source_pdf)

    copied_blocks = source.content.copy_blocks()
    copied_blocks[0][0]["content"] = "mutated"

    assert source.content.copy_blocks() == blocks


async def test_downstream_ocr_source_projection_raises_on_source_pdf_load(
    session_factory,
) -> None:
    document_id = uuid4()
    source_pdf = default_ocr_source_pdf()
    await _seed_document(
        session_factory,
        document_id=document_id,
        source_pdf=source_pdf,
    )

    async with session_factory() as session:
        document = await DocumentsRepository(session).get_for_ocr_source_load(
            document_id
        )
        assert document is not None
        assert document.artifact is not None
        with pytest.raises(InvalidRequestError, match="raiseload"):
            _ = document.artifact.source_pdf

    async with session_factory() as session:
        source = await load_document_ocr_source(session, document_id=document_id)

    assert source.source_pdf_byte_count == len(source_pdf)
    assert not hasattr(source, "source_pdf")


async def test_pdf_backed_layout_source_uses_hydrated_canonical_content(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    blocks: OcrBlocksPayload = [[canonical_ocr_block("Document text.")]]
    await _seed_document(
        session_factory,
        document_id=document_id,
        blocks=blocks,
    )
    external_parse_calls = 0
    real_external_parse = ocr_content_module.parse_external_ocr_blocks_payload

    def counting_external_parse(payload: object) -> OcrBlocksPayload:
        nonlocal external_parse_calls
        external_parse_calls += 1
        return real_external_parse(payload)

    monkeypatch.setattr(
        ocr_content_module,
        "parse_external_ocr_blocks_payload",
        counting_external_parse,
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
    assert external_parse_calls == 0
    assert layout_source.alignment_mode == "dynamic"
    assert layout_source.alignment_fallback_reason is None


async def test_layout_source_loads_one_complete_persisted_alignment_index(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
        pdf_line_index_source_pdf_sha256="c" * 64,
    )
    expected_index = SelectionAlignmentIndex(lines=())
    calls: list[tuple[set[int], UUID]] = []

    class FakeAlignmentIndexService:
        async def require_current_alignment_index(
            self,
            *,
            source,
            page_indices: set[int],
            session,
        ) -> SelectionAlignmentIndex:
            calls.append((page_indices, source.document_id))
            return expected_index

    def fail_dynamic_builder(*_args: object, **_kwargs: object) -> list:
        raise AssertionError("current persisted alignment must skip dynamic build")

    monkeypatch.setattr(
        ocr_source_module,
        "AlignmentIndexService",
        FakeAlignmentIndexService,
    )
    monkeypatch.setattr(
        layout_regions_module,
        "_build_layout_document_fragment_spans",
        fail_dynamic_builder,
    )

    layout_source = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )

    expected_pages = {
        page.page_index for page in layout_source.ocr_source.pdf_line_index.pages
    }
    assert calls == [(expected_pages, document_id)]
    assert layout_source.alignment_mode == "persisted"
    assert layout_source.alignment_fallback_reason is None
    assert (
        layout_source.layout_context.region_resolver.alignment_index is expected_index
    )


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
    await _seed_document(
        session_factory,
        document_id=document_id,
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
        pdf_line_index_source_pdf_sha256="c" * 64,
    )
    dynamic_build_calls = 0

    class UnavailableAlignmentIndexService:
        async def require_current_alignment_index(self, **_kwargs):
            raise AlignmentUnavailableError(
                requested_page_indices=[0, 1],
                missing_page_indices=missing_pages,
                stale_page_indices=stale_pages,
            )

    def count_dynamic_builder(*_args: object, **_kwargs: object) -> list:
        nonlocal dynamic_build_calls
        dynamic_build_calls += 1
        return []

    monkeypatch.setattr(
        ocr_source_module,
        "AlignmentIndexService",
        UnavailableAlignmentIndexService,
    )
    monkeypatch.setattr(
        layout_regions_module,
        "_build_layout_document_fragment_spans",
        count_dynamic_builder,
    )

    layout_source = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )

    assert dynamic_build_calls == 1
    assert layout_source.alignment_mode == "dynamic"
    assert layout_source.alignment_fallback_reason == "alignment_unavailable"
    assert layout_source.layout_context.region_resolver.alignment_index is None


async def test_layout_source_falls_back_when_required_alignment_hashes_are_missing(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    dynamic_build_calls = 0

    class FailIfCalledAlignmentIndexService:
        async def require_current_alignment_index(self, **_kwargs):
            raise AssertionError("missing hashes must not query alignment shards")

    def count_dynamic_builder(*_args: object, **_kwargs: object) -> list:
        nonlocal dynamic_build_calls
        dynamic_build_calls += 1
        return []

    monkeypatch.setattr(
        ocr_source_module,
        "AlignmentIndexService",
        FailIfCalledAlignmentIndexService,
    )
    monkeypatch.setattr(
        layout_regions_module,
        "_build_layout_document_fragment_spans",
        count_dynamic_builder,
    )

    layout_source = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )

    assert dynamic_build_calls == 1
    assert layout_source.alignment_fallback_reason == "missing_source_hashes"


async def test_layout_source_propagates_current_alignment_invariant_errors(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
        pdf_line_index_source_pdf_sha256="c" * 64,
    )

    class InvalidAlignmentIndexService:
        async def require_current_alignment_index(self, **_kwargs):
            raise AlignmentInvariantError("malformed current alignment")

    monkeypatch.setattr(
        ocr_source_module,
        "AlignmentIndexService",
        InvalidAlignmentIndexService,
    )

    with pytest.raises(AlignmentInvariantError, match="malformed current alignment"):
        await load_pdf_backed_ocr_layout_source(
            session_factory,
            document_id=document_id,
        )


async def test_document_ocr_source_rejects_pages_without_retained_blocks(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        blocks=[[]],
    )

    async with session_factory() as session:
        with pytest.raises(ValueError, match="retained text block"):
            await load_document_ocr_source(session, document_id=document_id)


async def test_document_ocr_source_mechanically_hydrates_canonical_persisted_blocks(
    session_factory,
) -> None:
    document_id = uuid4()
    blocks = _provider_rejected_persisted_blocks("Document text.")

    await _seed_document(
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
    await _seed_document(
        session_factory,
        document_id=document_id,
        include_pdf_line_index=False,
    )

    async with session_factory() as session:
        with pytest.raises(DocumentPdfLineIndexUnavailableError, match="retry OCR"):
            await load_document_ocr_source(session, document_id=document_id)


@pytest.mark.parametrize("stale_field", ["version", "source_digest"])
async def test_load_document_ocr_source_rejects_stale_pdf_line_index(
    session_factory,
    stale_field: str,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        pdf_line_index_version=(
            PDF_LINE_INDEX_VERSION + 1 if stale_field == "version" else None
        ),
        pdf_line_index_source_pdf_sha256=(
            "f" * 64 if stale_field == "source_digest" else None
        ),
    )

    async with session_factory() as session:
        with pytest.raises(DocumentPdfLineIndexStaleError):
            await load_document_ocr_source(session, document_id=document_id)


async def test_load_document_ocr_source_rejects_partial_pdf_line_index_metadata(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
    )
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.pdf_line_index_version = None
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(DocumentPdfLineIndexInvariantError, match="partially"):
            await load_document_ocr_source(session, document_id=document_id)


async def _seed_document(
    session_factory,
    *,
    document_id: UUID,
    source_pdf: bytes | None = None,
    markdown: str = "Document text.",
    blocks: OcrBlocksPayload | None = None,
    ocr_markdown_sha256: str | None = None,
    ocr_blocks_sha256: str | None = None,
    source_pdf_sha256: str | None = None,
    include_pdf_line_index: bool = True,
    pdf_line_index_version: int | None = None,
    pdf_line_index_source_pdf_sha256: str | None = None,
) -> None:
    stored_source_pdf = (
        source_pdf if source_pdf is not None else default_ocr_source_pdf()
    )
    stored_source_pdf_sha256 = source_pdf_sha256 or "d" * 64
    line_index = build_pdf_line_index(stored_source_pdf)
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=len(stored_source_pdf),
                checksum_sha256="a" * 64,
                status=DocumentStatus.ocr_ready,
            )
        )
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=stored_source_pdf,
            ocr_markdown=markdown,
            ocr_blocks_json=blocks
            if blocks is not None
            else [[canonical_ocr_block(markdown)]],
            ocr_markdown_sha256=ocr_markdown_sha256,
            ocr_blocks_sha256=ocr_blocks_sha256,
            source_pdf_sha256=stored_source_pdf_sha256,
        )
        if include_pdf_line_index:
            artifact.pdf_line_index_json = line_index.to_payload()
            artifact.pdf_line_index_version = (
                pdf_line_index_version
                if pdf_line_index_version is not None
                else PDF_LINE_INDEX_VERSION
            )
            artifact.pdf_line_index_source_pdf_sha256 = (
                pdf_line_index_source_pdf_sha256 or stored_source_pdf_sha256
            )
        session.add(artifact)
        await session.flush()
        if not include_pdf_line_index:
            await session.execute(
                update(DocumentArtifact)
                .where(DocumentArtifact.document_id == document_id)
                .values(
                    pdf_line_index_json=null(),
                    pdf_line_index_version=null(),
                    pdf_line_index_source_pdf_sha256=null(),
                )
            )
        await session.commit()


def _provider_rejected_persisted_blocks(content: str) -> OcrBlocksPayload:
    block = dict(canonical_ocr_block(content))
    block["persisted_app_metadata"] = {"trusted_artifact": True}
    return cast(OcrBlocksPayload, [[block]])
