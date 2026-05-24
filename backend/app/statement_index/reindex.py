from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.session import get_session_factory
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import sanitize_resolved_statements_for_app


LEGACY_IMPORT_STATUSES = {
    DocumentStatus.statements_ready,
    DocumentStatus.indexing_pending,
    DocumentStatus.chunks_pending,
    DocumentStatus.indexed,
    DocumentStatus.indexing_failed,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Import legacy DocumentArtifact.resolved_statements_json snapshots into "
            "statement index rows."
        )
    )
    parser.add_argument(
        "--import-legacy-artifact-json",
        action="store_true",
        help=(
            "Required safety flag. Imports legacy artifact JSON snapshots into "
            "document_statements."
        ),
    )
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument(
        "--document-id",
        type=UUID,
        help="Import legacy artifact JSON for a single document id.",
    )
    target_group.add_argument(
        "--all-with-legacy-artifact-json",
        action="store_true",
        help=(
            "Import legacy artifact JSON for completed documents that still have "
            "resolved_statements_json snapshots."
        ),
    )
    return parser


async def list_legacy_artifact_json_document_ids(
    session_factory: async_sessionmaker[AsyncSession],
) -> list[UUID]:
    async with session_factory() as session:
        rows = await session.execute(
            select(Document.id, DocumentArtifact.resolved_statements_json)
            .join(DocumentArtifact, DocumentArtifact.document_id == Document.id)
            .where(
                Document.status.in_(list(LEGACY_IMPORT_STATUSES)),
            )
            .order_by(Document.created_at.asc())
        )
        return [
            UUID(str(document_id))
            for document_id, resolved_statements_json in rows.all()
            if resolved_statements_json is not None
        ]


async def import_legacy_artifact_json_document(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    document_id: UUID,
) -> bool:
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        if (
            document is None
            or document.status not in LEGACY_IMPORT_STATUSES
            or artifact is None
            or artifact.resolved_statements_json is None
        ):
            return False
        artifact.resolved_statements_json = sanitize_resolved_statements_for_app(
            artifact.resolved_statements_json
        )
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            resolved_statements_json=artifact.resolved_statements_json,
            ocr_markdown=artifact.ocr_markdown,
        )
        await session.commit()
        return True


async def import_legacy_artifact_json_documents(
    *,
    document_ids: Sequence[UUID],
    session_factory: async_sessionmaker[AsyncSession],
) -> int:
    count = 0
    for document_id in document_ids:
        if await import_legacy_artifact_json_document(
            session_factory=session_factory,
            document_id=document_id,
        ):
            count += 1
    return count


async def run(
    args: argparse.Namespace,
    *,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> int:
    resolved_session_factory = session_factory or get_session_factory()
    if not getattr(args, "import_legacy_artifact_json", False):
        print("Refusing to import without --import-legacy-artifact-json.")
        return 2
    if args.document_id is not None:
        document_ids = [args.document_id]
    else:
        document_ids = await list_legacy_artifact_json_document_ids(
            resolved_session_factory
        )

    count = await import_legacy_artifact_json_documents(
        document_ids=document_ids,
        session_factory=resolved_session_factory,
    )
    print(f"Imported legacy artifact JSON for {count} document(s).")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
