"""Persistence boundary for page-sharded document alignment data.

Rows mirror ``AlignmentPageShard``: scalar columns support summary and
provenance lookups, while ``alignment_json`` remains the stable shard payload
consumed by selection resolution.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import delete, exists, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from doc_processing.selection.alignment import AlignmentPageShard


@dataclass(frozen=True, slots=True)
class PageSummaryRow:
    """Scalar projection of a stored alignment page without shard JSON."""

    page_index: int
    alignment_version: int
    pipeline_generation_id: UUID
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
    pipeline_generation_id: UUID


def _alignment_page_from_shard(
    *,
    document_id: UUID,
    shard: AlignmentPageShard,
) -> DocumentAlignmentPage:
    """Copy a validated shard into ORM fields without reinterpreting JSON."""

    return DocumentAlignmentPage(
        document_id=document_id,
        page_index=shard.page_index,
        alignment_version=shard.alignment_version,
        pipeline_generation_id=shard.pipeline_generation_id,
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
        expected_pipeline_generation_id: UUID,
        expected_ocr_revision: int,
    ) -> list[DocumentAlignmentPage]:
        if not page_indices:
            return []
        statement = (
            select(DocumentAlignmentPage)
            .join(
                DocumentArtifact,
                DocumentArtifact.document_id == DocumentAlignmentPage.document_id,
            )
            .where(DocumentAlignmentPage.document_id == document_id)
            .where(DocumentAlignmentPage.page_index.in_(list(page_indices)))
            .where(DocumentArtifact.ocr_revision == expected_ocr_revision)
            .where(
                exists(
                    select(Document.id).where(
                        Document.id == document_id,
                        Document.pipeline_generation_id
                        == expected_pipeline_generation_id,
                    )
                )
            )
            .execution_options(populate_existing=True)
        )
        result = await self.session.scalars(
            statement.order_by(DocumentAlignmentPage.page_index.asc())
        )
        return list(result.all())

    async def list_alignment_page_identities(
        self,
        *,
        document_id: UUID,
        expected_pipeline_generation_id: UUID,
        expected_ocr_revision: int,
    ) -> tuple[AlignmentPageIdentityRow, ...]:
        """Read deterministic page/source identities without shard hydration."""

        result = await self.session.execute(
            select(
                DocumentAlignmentPage.page_index,
                DocumentAlignmentPage.alignment_version,
                DocumentAlignmentPage.pipeline_generation_id,
            )
            .join(
                DocumentArtifact,
                DocumentArtifact.document_id == DocumentAlignmentPage.document_id,
            )
            .where(DocumentAlignmentPage.document_id == document_id)
            .where(DocumentArtifact.ocr_revision == expected_ocr_revision)
            .where(
                exists(
                    select(Document.id).where(
                        Document.id == document_id,
                        Document.pipeline_generation_id
                        == expected_pipeline_generation_id,
                    )
                )
            )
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
        expected_pipeline_generation_id: UUID,
        expected_ocr_revision: int,
    ) -> PageSummaryRow | None:
        """Read provenance and coverage columns without loading shard JSON."""

        result = await self.session.execute(
            select(
                DocumentAlignmentPage.page_index,
                DocumentAlignmentPage.alignment_version,
                DocumentAlignmentPage.pipeline_generation_id,
                DocumentAlignmentPage.mapped_line_count,
                DocumentAlignmentPage.markdown_start_offset,
                DocumentAlignmentPage.markdown_end_offset,
                DocumentAlignmentPage.markdown_start_line,
                DocumentAlignmentPage.markdown_end_line,
                DocumentAlignmentPage.confidence,
            )
            .join(
                DocumentArtifact,
                DocumentArtifact.document_id == DocumentAlignmentPage.document_id,
            )
            .where(
                DocumentAlignmentPage.document_id == document_id,
                DocumentAlignmentPage.page_index == page_index,
                DocumentArtifact.ocr_revision == expected_ocr_revision,
                exists(
                    select(Document.id).where(
                        Document.id == document_id,
                        Document.pipeline_generation_id
                        == expected_pipeline_generation_id,
                    )
                ),
            )
        )
        row = result.one_or_none()
        if row is None:
            return None
        return PageSummaryRow(*row)
