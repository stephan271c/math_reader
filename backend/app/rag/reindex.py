"""CLI helpers for regenerating persisted RAG chunks and embeddings."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.db.session import get_session_factory
from app.document_pipeline.tasks import process_document_rag
from app.documents.models import Document, DocumentArtifact
from app.ingestion.composition import build_admitted_rag_phase_dispatcher
from app.ingestion.ingest import DocumentIngestService
from app.observability.pipeline import PipelineTaskOutcome
from app.rag.ownership import RAGAdmissionOutcome, RAGLeasePolicy
from app.rag.embeddings import EmbeddingModelCache, EmbeddingRuntime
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
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    embedding_runtime: EmbeddingRuntime,
) -> int:
    """Regenerate RAG data inline or enqueue the same document-scoped work."""

    lease_policy = RAGLeasePolicy.from_settings(settings)
    rag_dispatcher = build_admitted_rag_phase_dispatcher(
        session_factory,
        settings=settings,
    )
    if args.document_id is not None:
        document_ids = [args.document_id]
    else:
        document_ids = await list_indexable_document_ids(session_factory)

    completed_count = 0
    skipped_count = 0
    for document_id in document_ids:
        async with session_factory() as session:
            ingest = DocumentIngestService(session)
            admission = await ingest.mark_rag_pending_for_retry(
                document_id,
                allow_prepared_handoff=True,
                force_reindex=True,
                lease_policy=lease_policy,
            )
            await session.commit()
        if admission.outcome is not RAGAdmissionOutcome.replaced:
            skipped_count += 1
            continue
        if args.enqueue:
            if admission.should_dispatch:
                await rag_dispatcher.dispatch(admission, parent_request_id=None)
                completed_count += 1
            else:
                skipped_count += 1
        else:
            outcome = await process_document_rag(
                document_id,
                settings=settings,
                lease_policy=lease_policy,
                session_factory=session_factory,
                embedding_runtime=embedding_runtime,
                expected_pipeline_generation_id=admission.pipeline_generation_id,
                run_token=admission.run_token,
            )
            if outcome is PipelineTaskOutcome.COMPLETED:
                completed_count += 1
            else:
                skipped_count += 1

    action = (
        f"Queued {completed_count} document(s)."
        if args.enqueue
        else f"Reindexed {completed_count} document(s)."
    )
    if skipped_count:
        action = f"{action[:-1]}; skipped {skipped_count} document(s)."
    print(action)
    return 1 if skipped_count else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    return asyncio.run(
        run(
            args,
            settings=settings,
            session_factory=get_session_factory(),
            embedding_runtime=EmbeddingModelCache(settings),
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
