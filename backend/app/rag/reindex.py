"""CLI helpers for regenerating persisted RAG chunks and embeddings."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.db.session import get_session_factory
from app.document_pipeline.dispatch import async_enqueue_document_rag
from app.documents.models import Document, DocumentArtifact
from app.rag.config import app_rag_chunking_config
from app.rag.indexing import RAGIndexingService
from app.statement_index.models import DocumentStatement


def build_parser() -> argparse.ArgumentParser:
    """Build the reindex CLI parser without opening database connections."""

    parser = argparse.ArgumentParser(
        description="Regenerate RAG chunks and embeddings for existing documents."
    )
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument(
        "--document-id",
        type=UUID,
        help="Regenerate RAG data for a single document id.",
    )
    target_group.add_argument(
        "--all-indexable",
        action="store_true",
        help=(
            "Regenerate RAG data for documents with OCR markdown, OCR blocks, "
            "and statement index rows."
        ),
    )
    parser.add_argument(
        "--enqueue",
        action="store_true",
        help="Enqueue Celery RAG tasks instead of indexing inline.",
    )
    return parser


async def list_indexable_document_ids(
    session_factory: async_sessionmaker[AsyncSession],
) -> list[UUID]:
    """Return documents with OCR artifacts and statement rows ready for RAG."""

    async with session_factory() as session:
        rows = await session.execute(
            select(Document.id)
            .join(DocumentArtifact, DocumentArtifact.document_id == Document.id)
            .join(DocumentStatement, DocumentStatement.document_id == Document.id)
            .where(
                DocumentArtifact.ocr_markdown.is_not(None),
                DocumentArtifact.ocr_blocks_json.is_not(None),
            )
            .group_by(Document.id, Document.created_at)
            .order_by(Document.created_at.asc())
        )
        return list(rows.scalars().all())


async def run(
    args: argparse.Namespace,
    *,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> int:
    """Regenerate RAG data inline or enqueue the same document-scoped work."""

    resolved_session_factory = session_factory or get_session_factory()
    if args.document_id is not None:
        document_ids = [args.document_id]
    else:
        document_ids = await list_indexable_document_ids(resolved_session_factory)

    if args.enqueue:
        for document_id in document_ids:
            await async_enqueue_document_rag(
                document_id,
                parent_request_id=None,
                session_factory=resolved_session_factory,
            )
        count = len(document_ids)
    else:
        service = RAGIndexingService(resolved_session_factory)
        config = app_rag_chunking_config(get_settings())
        for document_id in document_ids:
            await service.run_rag_chunking(
                document_id=document_id,
                config=config,
            )
        count = len(document_ids)

    message = (
        f"Queued {count} document(s)."
        if args.enqueue
        else f"Reindexed {count} document(s)."
    )
    print(message)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
