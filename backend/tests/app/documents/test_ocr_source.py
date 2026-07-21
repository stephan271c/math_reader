from __future__ import annotations

from typing import cast
from uuid import UUID, uuid4

import pytest

import doc_processing.layout.ocr_content as ocr_content_module
from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.documents.ocr_source import (
    build_pdf_backed_ocr_layout_source,
    load_document_ocr_source,
)
from doc_processing.layout.bbox_index import (
    OcrBlocksPayload,
)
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
    assert source.source_pdf == source_pdf
    assert source.content.markdown == "Theorem 1."
    assert source.content.copy_blocks() == blocks
    assert source.content.page_count == 2
    assert source.content.block_count == 1
    assert source.source_pdf_byte_count == len(source_pdf)
    assert source.ocr_markdown_sha256 == "a" * 64
    assert source.ocr_blocks_sha256 == "b" * 64
    assert source.source_pdf_sha256 == "c" * 64

    copied_blocks = source.content.copy_blocks()
    copied_blocks[0][0]["content"] = "mutated"

    assert source.content.copy_blocks() == blocks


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
    assert external_parse_calls == 1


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


async def test_document_ocr_source_rejects_malformed_persisted_blocks(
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
        with pytest.raises(ValueError, match="extra keys"):
            await load_document_ocr_source(session, document_id=document_id)


async def test_load_document_ocr_source_missing_document_raises_pipeline_missing(
    session_factory,
) -> None:
    async with session_factory() as session:
        with pytest.raises(DocumentPipelineDocumentMissing):
            await load_document_ocr_source(session, document_id=uuid4())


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
) -> None:
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=15,
                checksum_sha256="a" * 64,
                status=DocumentStatus.ocr_ready,
            )
        )
        session.add(
            DocumentArtifact(
                document_id=document_id,
                source_pdf=(
                    source_pdf if source_pdf is not None else default_ocr_source_pdf()
                ),
                ocr_markdown=markdown,
                ocr_blocks_json=blocks
                if blocks is not None
                else [[canonical_ocr_block(markdown)]],
                ocr_markdown_sha256=ocr_markdown_sha256,
                ocr_blocks_sha256=ocr_blocks_sha256,
                source_pdf_sha256=source_pdf_sha256,
            )
        )
        await session.commit()


def _provider_rejected_persisted_blocks(content: str) -> OcrBlocksPayload:
    block = dict(canonical_ocr_block(content))
    block["persisted_app_metadata"] = {"trusted_artifact": True}
    return cast(OcrBlocksPayload, [[block]])
