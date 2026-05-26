from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.models import DocumentAlignmentPage
from doc_processing.selection.alignment import SelectionAlignmentPageShard


def _alignment_page_from_shard(
    *,
    document_id: UUID,
    shard: SelectionAlignmentPageShard,
) -> DocumentAlignmentPage:
    source_hashes = shard.source_hashes
    return DocumentAlignmentPage(
        document_id=document_id,
        page_index=shard.page_index,
        alignment_version=int(shard.alignment_json.get("source_alignment_version", 0)),
        source_ocr_markdown_sha256=source_hashes.get("ocr_markdown_sha256"),
        source_ocr_blocks_sha256=source_hashes.get("ocr_blocks_sha256"),
        source_pdf_sha256=source_hashes.get("source_pdf_sha256"),
        pdf_line_count=shard.pdf_line_count,
        mapped_line_count=shard.mapped_line_count,
        markdown_start_offset=shard.markdown_start_offset,
        markdown_end_offset=shard.markdown_end_offset,
        markdown_start_line=shard.markdown_start_line,
        markdown_end_line=shard.markdown_end_line,
        confidence=shard.confidence,
        alignment_json=shard.alignment_json,
    )


class DocumentAlignmentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def replace_alignment_pages(
        self,
        *,
        document_id: UUID,
        shards: Sequence[SelectionAlignmentPageShard],
    ) -> list[DocumentAlignmentPage]:
        await self.delete_alignment_pages(document_id=document_id)
        pages: list[DocumentAlignmentPage] = []
        for shard in shards:
            page = _alignment_page_from_shard(document_id=document_id, shard=shard)
            self.session.add(page)
            pages.append(page)
        await self.session.flush()
        return pages

    async def add_alignment_page(
        self,
        *,
        document_id: UUID,
        shard: SelectionAlignmentPageShard,
    ) -> DocumentAlignmentPage:
        page = _alignment_page_from_shard(document_id=document_id, shard=shard)
        self.session.add(page)
        return page

    async def delete_alignment_pages(self, *, document_id: UUID) -> None:
        await self.session.execute(
            delete(DocumentAlignmentPage).where(
                DocumentAlignmentPage.document_id == document_id
            )
        )

    async def list_alignment_pages(
        self,
        *,
        document_id: UUID,
        page_indices: Sequence[int] | None = None,
    ) -> list[DocumentAlignmentPage]:
        statement = select(DocumentAlignmentPage).where(
            DocumentAlignmentPage.document_id == document_id
        )
        if page_indices is not None:
            if not page_indices:
                return []
            statement = statement.where(
                DocumentAlignmentPage.page_index.in_(list(page_indices))
            )
        result = await self.session.scalars(
            statement.order_by(DocumentAlignmentPage.page_index.asc())
        )
        return list(result.all())

    async def get_alignment_page(
        self,
        *,
        document_id: UUID,
        page_index: int,
    ) -> DocumentAlignmentPage | None:
        return await self.session.get(
            DocumentAlignmentPage,
            {"document_id": document_id, "page_index": page_index},
        )
