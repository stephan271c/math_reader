"""Bounded, explicit admission of document search metadata from persisted OCR."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import dataclass, field
import json
from uuid import UUID

from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.db.models  # noqa: F401
from app.api.extraction_config import resolve_request_extraction_config
from app.core.config import Settings, get_settings
from app.db.session import task_session_factory_context
from app.document_pipeline.dispatch import CeleryDocumentPipelinePublisher
from app.document_pipeline.tasks import build_celery_document_pipeline_publisher
from app.documents.exceptions import DocumentMetadataRetryNotAllowedError
from app.documents.models import Document, DocumentArtifact, DocumentSearchMetadata
from app.ingestion.document_metadata import metadata_retry_reference
from app.ingestion.extraction_config_handoff import reference_from_admitted_config
from app.ingestion.schemas import ExtractionPipelineConfig
from app.projects.models import ProjectDocument


@dataclass
class BackfillReport:
    eligible: int = 0
    queued: int = 0
    skipped: int = 0
    failed: int = 0
    reasons: Counter[str] = field(default_factory=Counter)
    next_after: str | None = None


async def backfill_document_metadata(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    settings: Settings,
    publisher: CeleryDocumentPipelinePublisher,
    limit: int = 50,
    after: UUID | None = None,
    project_id: UUID | None = None,
    regenerate: bool = False,
    enqueue: bool = False,
    admit_current_config: bool = False,
    chunk_limit: int | None = None,
) -> BackfillReport:
    """Inspect one page; enqueue only when explicitly requested by the operator."""
    if not 1 <= limit <= 500:
        raise ValueError("limit must be between 1 and 500")
    if chunk_limit is not None and (chunk_limit < 1 or not admit_current_config):
        raise ValueError(
            "chunk_limit requires --admit-current-config and a positive value"
        )
    current = and_(
        DocumentSearchMetadata.status == "succeeded",
        DocumentSearchMetadata.source_generation_id == Document.pipeline_generation_id,
        DocumentSearchMetadata.source_revision == DocumentArtifact.ocr_revision,
    )
    query = (
        select(Document.id)
        .join(DocumentArtifact, DocumentArtifact.document_id == Document.id)
        .outerjoin(
            DocumentSearchMetadata, DocumentSearchMetadata.document_id == Document.id
        )
        .where(
            DocumentArtifact.ocr_markdown.is_not(None),
            DocumentArtifact.ocr_markdown != "",
        )
        .order_by(Document.id)
        .limit(limit + 1)
    )
    if not regenerate:
        query = query.where(or_(DocumentSearchMetadata.document_id.is_(None), ~current))
    if after is not None:
        query = query.where(Document.id > after)
    if project_id is not None:
        query = query.where(
            select(ProjectDocument.document_id)
            .where(
                ProjectDocument.document_id == Document.id,
                ProjectDocument.project_id == project_id,
            )
            .exists()
        )
    async with session_factory() as session:
        ids = list(await session.scalars(query))
    report = BackfillReport(eligible=min(len(ids), limit))
    if len(ids) > limit:
        report.next_after = str(ids[limit - 1])
    for document_id in ids[:limit]:
        try:
            async with session_factory() as session:
                try:
                    generation_id, reference = await metadata_retry_reference(
                        session, document_id
                    )
                except DocumentMetadataRetryNotAllowedError:
                    if not admit_current_config:
                        report.skipped += 1
                        report.reasons["missing_usable_captured_config"] += 1
                        continue
                    admitted = await resolve_request_extraction_config(
                        ExtractionPipelineConfig(chunk_limit=chunk_limit),
                        session=session,
                        settings=settings,
                    )
                    if admitted is None:
                        report.skipped += 1
                        report.reasons["extraction_settings_not_configured"] += 1
                        continue
                    document = await session.get(Document, document_id)
                    if document is None:
                        report.skipped += 1
                        report.reasons["document_removed"] += 1
                        continue
                    generation_id = document.pipeline_generation_id
                    reference = reference_from_admitted_config(admitted)
            if not enqueue:
                report.skipped += 1
                report.reasons["dry_run"] += 1
                continue
            dispatch = await publisher.dispatch_metadata(
                document_id,
                reference,
                expected_generation_id=generation_id,
                parent_request_id=None,
                regenerate=regenerate,
            )
            if dispatch is None:
                report.skipped += 1
                report.reasons["already_current_active_or_source_changed"] += 1
            else:
                report.queued += 1
        except Exception as exc:
            # A bounded maintenance page continues after an individual admission
            # or broker failure. Only exception classes enter operator reports.
            report.failed += 1
            report.reasons[type(exc).__name__] += 1
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit", type=int, default=50, help="Maximum eligible records (1–500)"
    )
    parser.add_argument(
        "--after", type=UUID, help="Resume from next_after in the previous report"
    )
    parser.add_argument("--project-id", type=UUID)
    parser.add_argument(
        "--enqueue",
        action="store_true",
        help="Publish paid metadata work; default is a dry run",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Include already-current results; never replace live work",
    )
    parser.add_argument(
        "--admit-current-config",
        action="store_true",
        help="Admit existing extraction settings for records without a usable captured reference",
    )
    parser.add_argument(
        "--chunk-limit", type=int, help="Chunk limit only for newly admitted settings"
    )
    args = parser.parse_args()
    if not 1 <= args.limit <= 500:
        parser.error("--limit must be between 1 and 500")
    if args.chunk_limit is not None and (
        args.chunk_limit < 1 or not args.admit_current_config
    ):
        parser.error(
            "--chunk-limit requires --admit-current-config and a positive value"
        )

    async def run() -> BackfillReport:
        settings = get_settings()
        async with task_session_factory_context() as session_factory:
            return await backfill_document_metadata(
                session_factory,
                settings=settings,
                publisher=build_celery_document_pipeline_publisher(
                    session_factory, settings
                ),
                **vars(args),
            )

    print(json.dumps(vars(asyncio.run(run())), sort_keys=True))


if __name__ == "__main__":
    main()
