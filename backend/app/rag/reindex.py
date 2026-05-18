from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.session import get_session_factory
from app.documents.models import Document, DocumentArtifact
from app.rag.indexing import RAGIndexingService
from app.rag.tasks import enqueue_document_rag
from doc_processing.retrieval.contracts import RAGChunkingConfig


def build_parser() -> argparse.ArgumentParser:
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
            "and resolved statements."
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
    async with session_factory() as session:
        rows = await session.execute(
            select(
                Document.id,
                DocumentArtifact.ocr_markdown,
                DocumentArtifact.ocr_blocks_json,
                DocumentArtifact.resolved_statements_json,
            )
            .join(DocumentArtifact, DocumentArtifact.document_id == Document.id)
            .order_by(Document.created_at.asc())
        )
        return [
            UUID(str(document_id))
            for (
                document_id,
                ocr_markdown,
                ocr_blocks_json,
                resolved_statements_json,
            ) in rows.all()
            if ocr_markdown is not None
            and ocr_blocks_json is not None
            and resolved_statements_json is not None
        ]


async def reindex_documents(
    *,
    document_ids: Sequence[UUID],
    session_factory: async_sessionmaker[AsyncSession],
    enqueue: bool,
) -> int:
    if enqueue:
        for document_id in document_ids:
            enqueue_document_rag(document_id)
        return len(document_ids)

    service = RAGIndexingService(session_factory)
    for document_id in document_ids:
        await service.run_rag_chunking(
            document_id=document_id,
            config=RAGChunkingConfig(),
        )
    return len(document_ids)


async def run(
    args: argparse.Namespace,
    *,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> int:
    resolved_session_factory = session_factory or get_session_factory()
    if args.document_id is not None:
        document_ids = [args.document_id]
    else:
        document_ids = await list_indexable_document_ids(resolved_session_factory)

    count = await reindex_documents(
        document_ids=document_ids,
        session_factory=resolved_session_factory,
        enqueue=args.enqueue,
    )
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
