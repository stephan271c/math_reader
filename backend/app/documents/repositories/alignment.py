"""Persistence boundary for page-sharded document alignment data.

Rows mirror ``AlignmentPageShard``: scalar columns support summary and
provenance lookups, while ``alignment_json`` remains the stable shard payload
consumed by selection resolution.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.models import DocumentAlignmentPage
from doc_processing.selection.alignment import AlignmentPageShard


@dataclass(frozen=True, slots=True)
class PageSummaryRow:
    """Scalar projection of a stored alignment page without shard JSON."""

    page_index: int
    alignment_version: int
    source_ocr_markdown_sha256: str | None
    source_ocr_blocks_sha256: str | None
    source_pdf_sha256: str | None
    mapped_line_count: int
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    confidence: str | None


@dataclass(frozen=True, slots=True)
class AlignmentPageIdentityRow:
    """Alignment provenance projection that deliberately excludes shard JSON."""

    page_index: int
    alignment_version: int
    source_ocr_markdown_sha256: str | None
    source_ocr_blocks_sha256: str | None
    source_pdf_sha256: str | None


def _alignment_page_from_shard(
    *,
    document_id: UUID,
    shard: AlignmentPageShard,
) -> DocumentAlignmentPage:
    """Copy a validated shard into ORM fields without reinterpreting JSON."""

    source_hashes = shard.source_hashes
    return DocumentAlignmentPage(
        document_id=document_id,
        page_index=shard.page_index,
        alignment_version=shard.alignment_version,
        source_ocr_markdown_sha256=source_hashes.ocr_markdown_sha256,
        source_ocr_blocks_sha256=source_hashes.ocr_blocks_sha256,
        source_pdf_sha256=source_hashes.source_pdf_sha256,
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
    """Stores alignment page shards; callers own commit and rollback scope."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def replace_alignment_pages(
        self,
        *,
        document_id: UUID,
        shards: Sequence[AlignmentPageShard],
    ) -> list[DocumentAlignmentPage]:
        """Replace all page shards for a document in the current transaction."""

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
        shard: AlignmentPageShard,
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
        page_indices: Sequence[int],
    ) -> list[DocumentAlignmentPage]:
        if not page_indices:
            return []
        statement = (
            select(DocumentAlignmentPage)
            .where(DocumentAlignmentPage.document_id == document_id)
            .where(DocumentAlignmentPage.page_index.in_(list(page_indices)))
        )
        result = await self.session.scalars(
            statement.order_by(DocumentAlignmentPage.page_index.asc())
        )
        return list(result.all())

    async def list_alignment_page_identities(
        self,
        *,
        document_id: UUID,
    ) -> tuple[AlignmentPageIdentityRow, ...]:
        """Read deterministic page/source identities without shard hydration."""

        result = await self.session.execute(
            select(
                DocumentAlignmentPage.page_index,
                DocumentAlignmentPage.alignment_version,
                DocumentAlignmentPage.source_ocr_markdown_sha256,
                DocumentAlignmentPage.source_ocr_blocks_sha256,
                DocumentAlignmentPage.source_pdf_sha256,
            )
            .where(DocumentAlignmentPage.document_id == document_id)
            .order_by(DocumentAlignmentPage.page_index.asc())
        )
        return tuple(AlignmentPageIdentityRow(*row) for row in result.all())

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

    async def get_page_summary_row(
        self,
        *,
        document_id: UUID,
        page_index: int,
    ) -> PageSummaryRow | None:
        """Read provenance and coverage columns without loading shard JSON."""

        result = await self.session.execute(
            select(
                DocumentAlignmentPage.page_index,
                DocumentAlignmentPage.alignment_version,
                DocumentAlignmentPage.source_ocr_markdown_sha256,
                DocumentAlignmentPage.source_ocr_blocks_sha256,
                DocumentAlignmentPage.source_pdf_sha256,
                DocumentAlignmentPage.mapped_line_count,
                DocumentAlignmentPage.markdown_start_offset,
                DocumentAlignmentPage.markdown_end_offset,
                DocumentAlignmentPage.markdown_start_line,
                DocumentAlignmentPage.markdown_end_line,
                DocumentAlignmentPage.confidence,
            ).where(
                DocumentAlignmentPage.document_id == document_id,
                DocumentAlignmentPage.page_index == page_index,
            )
        )
        row = result.one_or_none()
        if row is None:
            return None
        return PageSummaryRow(*row)
