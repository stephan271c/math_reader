"""Refresh persisted RAG keyword text without recomputing embeddings."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.db.models  # noqa: F401  # Register all ORM relationships for CLI use.
from app.db.session import get_session_factory
from app.rag.models import DocumentChunk
from doc_processing.retrieval.search_normalization import (
    SEARCH_NORMALIZATION_PROFILE,
    normalize_search_text,
)

DEFAULT_BATCH_SIZE = 500


@dataclass(frozen=True, slots=True)
class SearchTextRefreshResult:
    """Counts from one deterministic search-text refresh."""

    profile: str
    scanned: int
    changed: int
    updated: int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Refresh persisted document chunk search_text without recomputing "
            "chunk embeddings."
        )
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--document-id", type=UUID)
    target.add_argument("--all", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser


async def refresh_search_text(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    document_id: UUID | None,
    dry_run: bool,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> SearchTextRefreshResult:
    """Recompute stored keyword text from canonical chunk text in bounded batches."""

    if batch_size <= 0:
        raise ValueError("Search-text refresh batch size must be greater than zero.")

    scanned = 0
    changed = 0
    updated = 0
    last_id: UUID | None = None
    while True:
        async with session_factory() as session:
            stmt = select(
                DocumentChunk.id,
                DocumentChunk.text,
                DocumentChunk.search_text,
            ).order_by(DocumentChunk.id.asc())
            if document_id is not None:
                stmt = stmt.where(DocumentChunk.document_id == document_id)
            if last_id is not None:
                stmt = stmt.where(DocumentChunk.id > last_id)
            rows = (await session.execute(stmt.limit(batch_size))).all()
            if not rows:
                break

            for chunk_id, text, current_search_text in rows:
                normalized = normalize_search_text(text)
                scanned += 1
                if normalized == current_search_text:
                    continue
                changed += 1
                if dry_run:
                    continue
                await session.execute(
                    update(DocumentChunk)
                    .where(DocumentChunk.id == chunk_id)
                    .values(search_text=normalized)
                )
                updated += 1
            if not dry_run:
                await session.commit()
            last_id = rows[-1][0]

    return SearchTextRefreshResult(
        profile=SEARCH_NORMALIZATION_PROFILE,
        scanned=scanned,
        changed=changed,
        updated=updated,
    )


async def run(
    args: argparse.Namespace,
    *,
    session_factory: async_sessionmaker[AsyncSession],
) -> int:
    result = await refresh_search_text(
        session_factory,
        document_id=args.document_id,
        dry_run=args.dry_run,
        batch_size=args.batch_size,
    )
    print(
        f"profile={result.profile} scanned={result.scanned} "
        f"changed={result.changed} updated={result.updated}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(
        run(
            build_parser().parse_args(argv),
            session_factory=get_session_factory(),
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
