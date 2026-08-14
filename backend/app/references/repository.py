"""Persistence boundary for mutable external-reference corpora."""

from __future__ import annotations

from datetime import UTC, datetime
from base64 import urlsafe_b64encode
from hashlib import sha256
from typing import TYPE_CHECKING

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.references.models import (
    ReferenceCorpusSyncState,
    ReferenceDocument,
    ReferenceSearchChunk,
    ReferenceSection,
    ReferenceSource,
)
from doc_processing.retrieval.search_normalization import normalize_search_query

if TYPE_CHECKING:
    from app.references.contracts import (
        ParsedReferenceDocument,
        ReferenceSearchChunk as ChunkDraft,
    )


class ReferenceSyncConflictError(RuntimeError):
    """Raised when another synchronizer advances a corpus during preparation."""


class ReferenceRepository:
    """Read and replace reference documents within a caller-owned transaction."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def current_commit(self, source: ReferenceSource | str) -> str | None:
        state = await self.session.get(ReferenceCorpusSyncState, str(source))
        return state.upstream_commit if state is not None else None

    async def lock_and_require_commit(
        self,
        source: ReferenceSource | str,
        expected_commit: str | None,
    ) -> None:
        """Fence a prepared update against a concurrently completed sync."""

        source_value = ReferenceSource(source).value
        state = await self.session.scalar(
            select(ReferenceCorpusSyncState)
            .where(ReferenceCorpusSyncState.source == source_value)
            .with_for_update()
        )
        actual = state.upstream_commit if state is not None else None
        if actual != expected_commit:
            raise ReferenceSyncConflictError(
                f"{source_value} advanced from {expected_commit!r} to {actual!r} "
                "while the update was being prepared."
            )

    async def replace_document(
        self,
        document: "ParsedReferenceDocument",
        chunks: "tuple[ChunkDraft, ...]",
    ) -> ReferenceDocument:
        """Replace one document and all authoritative/derived children."""

        source = ReferenceSource(document.source).value
        await self.delete_document(source, document.source_key)
        record = ReferenceDocument(
            source=source,
            source_key=document.source_key,
            public_id=reference_document_public_id(source, document.source_key),
            title=document.title,
            normalized_title=normalize_reference_identity(document.title),
            canonical_url=document.canonical_url,
            raw_source=document.raw_source,
            markdown=document.markdown,
        )
        record.sections = [
            ReferenceSection(
                source=source,
                section_key=section.key,
                kind=section.kind,
                title=section.title,
                heading_path=list(section.heading_path),
                parent_key=section.parent_key,
                ordinal=section.ordinal,
                start_offset=section.start_offset,
                end_offset=section.end_offset,
                content=section.content,
                tag=section.tag.upper() if section.tag else None,
                linked_section_keys=list(section.linked_section_keys),
            )
            for section in document.sections
        ]
        record.chunks = [
            ReferenceSearchChunk(
                source=source,
                chunk_key=chunk.chunk_key,
                represented_section_keys=list(chunk.represented_section_keys),
                kind=chunk.kind,
                heading_path=list(chunk.heading_path),
                canonical_text=chunk.canonical_text,
                search_text=chunk.search_text,
                is_oversized=chunk.is_oversized,
                diagnostics=list(chunk.diagnostics),
                embedding=None,
            )
            for chunk in chunks
        ]
        self.session.add(record)
        await self.session.flush()
        return record

    async def delete_document(
        self, source: ReferenceSource | str, source_key: str
    ) -> bool:
        result = await self.session.execute(
            delete(ReferenceDocument).where(
                ReferenceDocument.source == ReferenceSource(source).value,
                ReferenceDocument.source_key == source_key,
            )
        )
        return bool(getattr(result, "rowcount", 0))

    async def delete_documents_for_source(self, source: ReferenceSource | str) -> None:
        """Delete one source's current corpus inside the caller's transaction."""

        await self.session.execute(
            delete(ReferenceDocument).where(
                ReferenceDocument.source == ReferenceSource(source).value
            )
        )

    async def record_completed_sync(
        self,
        source: ReferenceSource | str,
        upstream_commit: str,
        *,
        synced_at: datetime | None = None,
    ) -> None:
        """Advance state only after every prior mutation has flushed successfully."""

        source_value = ReferenceSource(source).value
        state = await self.session.get(ReferenceCorpusSyncState, source_value)
        timestamp = synced_at or datetime.now(UTC)
        if state is None:
            self.session.add(
                ReferenceCorpusSyncState(
                    source=source_value,
                    upstream_commit=upstream_commit,
                    last_synced_at=timestamp,
                )
            )
        else:
            state.upstream_commit = upstream_commit
            state.last_synced_at = timestamp
        await self.session.flush()

    async def get_document(
        self,
        source: ReferenceSource | str,
        source_key: str,
        *,
        with_sections: bool = True,
    ) -> ReferenceDocument | None:
        statement = select(ReferenceDocument).where(
            ReferenceDocument.source == ReferenceSource(source).value,
            ReferenceDocument.source_key == source_key,
        )
        if with_sections:
            statement = statement.options(selectinload(ReferenceDocument.sections))
        return await self.session.scalar(statement)

    async def get_section(
        self,
        source: ReferenceSource | str,
        source_key: str,
        section_key: str,
    ) -> ReferenceSection | None:
        return await self.session.scalar(
            select(ReferenceSection)
            .join(ReferenceDocument)
            .where(
                ReferenceDocument.source == ReferenceSource(source).value,
                ReferenceDocument.source_key == source_key,
                ReferenceSection.section_key == section_key,
            )
        )

    async def get_tagged_section(self, tag: str) -> ReferenceSection | None:
        return await self.session.scalar(
            select(ReferenceSection)
            .where(
                ReferenceSection.source == ReferenceSource.STACKS.value,
                ReferenceSection.tag == tag.strip().upper(),
            )
            .order_by(ReferenceSection.ordinal, ReferenceSection.section_key)
        )

    async def get_tagged_document_section(
        self, tag: str
    ) -> (
        tuple[ReferenceDocument, ReferenceSection, tuple[ReferenceSection, ...]] | None
    ):
        """Resolve a Stacks public tag and its explicitly linked proof sections."""

        row = (
            await self.session.execute(
                select(ReferenceDocument, ReferenceSection)
                .join(ReferenceSection)
                .where(
                    ReferenceSection.source == ReferenceSource.STACKS.value,
                    ReferenceSection.tag == tag.strip().upper(),
                )
                .order_by(ReferenceDocument.source_key, ReferenceSection.ordinal)
                .limit(1)
            )
        ).one_or_none()
        if row is None:
            return None
        document, section = row
        linked = ()
        if section.linked_section_keys:
            linked = tuple(
                await self.session.scalars(
                    select(ReferenceSection)
                    .where(
                        ReferenceSection.document_id == document.id,
                        ReferenceSection.section_key.in_(section.linked_section_keys),
                    )
                    .order_by(ReferenceSection.ordinal)
                )
            )
        return document, section, linked


def normalize_reference_identity(value: object) -> str:
    """Normalize an exact page/title identity without changing BM25 content."""

    return " ".join(normalize_search_query(str(value or "").replace("_", " ")).split())


def reference_document_public_id(source: ReferenceSource | str, source_key: str) -> str:
    """Return a stable opaque identity without disclosing upstream file layout."""

    source_value = ReferenceSource(source).value
    digest = sha256(f"{source_value}\0{source_key}".encode("utf-8")).digest()
    return urlsafe_b64encode(digest).decode("ascii").rstrip("=")
