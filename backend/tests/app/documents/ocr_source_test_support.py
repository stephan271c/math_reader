from __future__ import annotations

from typing import cast
from uuid import UUID, uuid4

from sqlalchemy import null, update

from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from doc_processing.layout.artifacts.ocr_blocks import OcrBlocksPayload
from doc_processing.layout.artifacts.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    build_pdf_line_index,
)
from tests.app.factories import default_ocr_source_pdf
from tests.ocr_fixtures import canonical_ocr_block


async def seed_ocr_document(
    session_factory,
    *,
    document_id: UUID,
    source_pdf: bytes | None = None,
    markdown: str = "Document text.",
    blocks: OcrBlocksPayload | None = None,
    include_pdf_line_index: bool = True,
    pdf_line_index_version: int | None = None,
    pipeline_generation_id: UUID | None = None,
) -> None:
    stored_source_pdf = (
        source_pdf if source_pdf is not None else default_ocr_source_pdf()
    )
    line_index = build_pdf_line_index(stored_source_pdf)
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                pipeline_generation_id=pipeline_generation_id or uuid4(),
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
        )
        if include_pdf_line_index:
            artifact.pdf_line_index_json = line_index.to_payload()
            artifact.pdf_line_index_version = (
                pdf_line_index_version
                if pdf_line_index_version is not None
                else PDF_LINE_INDEX_VERSION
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
                )
            )
        await session.commit()


def provider_rejected_persisted_blocks(content: str) -> OcrBlocksPayload:
    block = dict(canonical_ocr_block(content))
    block["persisted_app_metadata"] = {"trusted_artifact": True}
    return cast(OcrBlocksPayload, [[block]])
