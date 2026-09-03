"""Persistence boundary for one-to-one arXiv document provenance."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from uuid import UUID

from sqlalchemy import delete, exists, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.arxiv.models import (
    ArxivDocumentSource,
    ArxivReadSnapshot,
    ArxivReadSnapshotChatReference,
)
from app.db.upsert import postgres_upsert_insert
from doc_processing.arxiv import (
    ArxivIdentifier,
    ResolvedArxivMetadata,
    is_compatible_exact_resolution,
)
from doc_processing.arxiv.research import ArxivRenderer, admit_versioned_arxiv_id


@dataclass(frozen=True, slots=True)
class ArxivReadSnapshotDraft:
    versioned_arxiv_id: str
    title: str
    markdown: str
    renderer: ArxivRenderer
    converter_fingerprint: str
    fetched_at: datetime

    def __post_init__(self) -> None:
        admit_versioned_arxiv_id(self.versioned_arxiv_id)
        if any(
            "\x00" in value
            for value in (self.title, self.markdown, self.converter_fingerprint)
        ):
            raise ValueError("arXiv read snapshot text must not contain NUL bytes.")
        if not self.title.strip() or not self.markdown.strip():
            raise ValueError("arXiv read snapshot content must not be blank.")
        if not self.converter_fingerprint.strip():
            raise ValueError("arXiv converter fingerprint must not be blank.")
        if self.fetched_at.tzinfo is None or self.fetched_at.utcoffset() is None:
            raise ValueError("arXiv snapshot fetch time must be timezone-aware.")

    @property
    def content_hash(self) -> str:
        return sha256(self.markdown.encode("utf-8")).hexdigest()


class ArxivDocumentSourceRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        *,
        document_id: UUID,
        requested_identifier: ArxivIdentifier,
        metadata: ResolvedArxivMetadata,
    ) -> ArxivDocumentSource:
        exact_identifier = metadata.identifier
        if exact_identifier.requested_version is None:
            raise ValueError("Persisted arXiv provenance requires an exact version.")
        if not is_compatible_exact_resolution(requested_identifier, exact_identifier):
            raise ValueError("Resolved arXiv identity disagrees with the request.")
        record = ArxivDocumentSource(
            document_id=document_id,
            arxiv_id=exact_identifier.requested_id,
        )
        self.session.add(record)
        await self.session.flush()
        return record

    async def get(self, document_id: UUID) -> ArxivDocumentSource | None:
        """Load the immutable exact-version arXiv product identity."""

        return await self.session.get(ArxivDocumentSource, document_id)


class ArxivReadSnapshotRepository:
    """Persistence boundary for immutable exact-version read snapshots."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get(
        self,
        versioned_arxiv_id: str,
        *,
        read_at: datetime | None = None,
    ) -> ArxivReadSnapshot | None:
        exact_id = admit_versioned_arxiv_id(versioned_arxiv_id)
        record = await self.session.get(ArxivReadSnapshot, exact_id)
        if record is not None and read_at is not None:
            utc_read_at = _aware_utc(read_at)
            if utc_read_at > record.last_read_at:
                record.last_read_at = utc_read_at
                await self.session.flush()
        return record

    async def insert_if_absent(
        self,
        draft: ArxivReadSnapshotDraft,
        *,
        read_at: datetime | None = None,
    ) -> ArxivReadSnapshot:
        """Publish a complete candidate once and return the immutable winner."""

        fetched_at = _aware_utc(draft.fetched_at)
        effective_read_at = max(fetched_at, _aware_utc(read_at or fetched_at))
        await self.session.scalar(
            postgres_upsert_insert(ArxivReadSnapshot)
            .values(
                versioned_arxiv_id=draft.versioned_arxiv_id,
                title=draft.title,
                markdown=draft.markdown,
                content_hash=draft.content_hash,
                renderer=draft.renderer.value,
                converter_fingerprint=draft.converter_fingerprint,
                fetched_at=fetched_at,
                last_read_at=effective_read_at,
            )
            .on_conflict_do_nothing(
                index_elements=[ArxivReadSnapshot.versioned_arxiv_id]
            )
            .returning(ArxivReadSnapshot.versioned_arxiv_id)
        )
        record = await self.get(
            draft.versioned_arxiv_id,
            read_at=effective_read_at,
        )
        if record is None:
            raise RuntimeError("arXiv snapshot publication returned no winner.")
        return record

    async def retain_for_chat_message(
        self,
        *,
        message_id: UUID,
        versioned_arxiv_ids: set[str],
    ) -> None:
        for versioned_arxiv_id in sorted(versioned_arxiv_ids):
            exact_id = admit_versioned_arxiv_id(versioned_arxiv_id)
            await self.session.execute(
                postgres_upsert_insert(ArxivReadSnapshotChatReference)
                .values(message_id=message_id, versioned_arxiv_id=exact_id)
                .on_conflict_do_nothing(
                    index_elements=[
                        ArxivReadSnapshotChatReference.message_id,
                        ArxivReadSnapshotChatReference.versioned_arxiv_id,
                    ]
                )
            )

    async def delete_old_unreferenced(
        self,
        *,
        cutoff: datetime,
        limit: int,
    ) -> int:
        utc_cutoff = _aware_utc(cutoff)
        if type(limit) is not int or not 1 <= limit <= 1_000:
            raise ValueError("arXiv snapshot cleanup limit must be from 1 to 1000.")
        candidates = (
            select(ArxivReadSnapshot.versioned_arxiv_id)
            .where(
                ArxivReadSnapshot.last_read_at < utc_cutoff,
                ~exists().where(
                    ArxivReadSnapshotChatReference.versioned_arxiv_id
                    == ArxivReadSnapshot.versioned_arxiv_id
                ),
            )
            .order_by(
                ArxivReadSnapshot.last_read_at,
                ArxivReadSnapshot.versioned_arxiv_id,
            )
            .limit(limit)
            .with_for_update(skip_locked=True)
            .cte("old_unreferenced_arxiv_read_snapshots")
        )
        result = await self.session.execute(
            delete(ArxivReadSnapshot).where(
                ArxivReadSnapshot.versioned_arxiv_id.in_(
                    select(candidates.c.versioned_arxiv_id)
                )
            )
        )
        return int(getattr(result, "rowcount", 0))


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("arXiv snapshot timestamps must be timezone-aware.")
    return value.astimezone(UTC)


__all__ = [
    "ArxivDocumentSourceRepository",
    "ArxivReadSnapshotDraft",
    "ArxivReadSnapshotRepository",
]
