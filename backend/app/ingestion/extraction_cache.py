from __future__ import annotations

from collections.abc import Mapping
from uuid import UUID

from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.documents.models import DocumentStatementExtractionPart
from doc_processing.extraction.chunks import MarkdownChunk
from doc_processing.extraction.extraction_runner import (
    extraction_source_text_sha256,
)


class DocumentStatementExtractionCache:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        document_id: UUID,
    ) -> None:
        self.session_factory = session_factory
        self.document_id = document_id

    async def load_parts(
        self,
        *,
        run_key: str,
        chunks: list[MarkdownChunk],
    ) -> Mapping[str, dict]:
        if not chunks:
            return {}

        chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        async with self.session_factory() as session:
            result = await session.scalars(
                select(DocumentStatementExtractionPart).where(
                    DocumentStatementExtractionPart.document_id == self.document_id,
                    DocumentStatementExtractionPart.run_key == run_key,
                    DocumentStatementExtractionPart.chunk_id.in_(list(chunks_by_id)),
                )
            )
            rows = list(result.all())

        payloads: dict[str, dict] = {}
        for row in rows:
            chunk = chunks_by_id.get(row.chunk_id)
            if chunk is None:
                continue
            if row.source_start != chunk.start or row.source_end != chunk.end:
                continue
            if row.source_text_sha256 != extraction_source_text_sha256(
                chunk.source_text
            ):
                continue
            payloads[row.chunk_id] = dict(row.payload_json)
        return payloads

    async def clear_parts(
        self,
        *,
        run_key: str,
        chunks: list[MarkdownChunk],
    ) -> None:
        if not chunks:
            return

        async with self.session_factory() as session:
            await session.execute(
                delete(DocumentStatementExtractionPart).where(
                    DocumentStatementExtractionPart.document_id == self.document_id,
                    DocumentStatementExtractionPart.run_key == run_key,
                    DocumentStatementExtractionPart.chunk_id.in_(
                        [chunk.chunk_id for chunk in chunks]
                    ),
                )
            )
            await session.commit()

    async def store_part(
        self,
        *,
        run_key: str,
        chunk: MarkdownChunk,
        payload: dict,
    ) -> None:
        source_text_sha256 = extraction_source_text_sha256(chunk.source_text)
        values = {
            "source_start": chunk.start,
            "source_end": chunk.end,
            "source_text_sha256": source_text_sha256,
            "payload_json": payload,
        }
        async with self.session_factory() as session:
            result = await session.execute(
                update(DocumentStatementExtractionPart)
                .where(
                    DocumentStatementExtractionPart.document_id == self.document_id,
                    DocumentStatementExtractionPart.run_key == run_key,
                    DocumentStatementExtractionPart.chunk_id == chunk.chunk_id,
                )
                .values(**values)
            )
            if result.rowcount:
                await session.commit()
                return

            session.add(
                DocumentStatementExtractionPart(
                    document_id=self.document_id,
                    run_key=run_key,
                    chunk_id=chunk.chunk_id,
                    **values,
                )
            )
            try:
                await session.commit()
            except IntegrityError:
                await session.rollback()
                await session.execute(
                    update(DocumentStatementExtractionPart)
                    .where(
                        DocumentStatementExtractionPart.document_id == self.document_id,
                        DocumentStatementExtractionPart.run_key == run_key,
                        DocumentStatementExtractionPart.chunk_id == chunk.chunk_id,
                    )
                    .values(**values)
                )
                await session.commit()
