"""Content-incremental publication of worker-owned Wikipedia ZIM snapshots."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
from hashlib import sha256
import re
from urllib.parse import quote
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.external_sources.background_sync import (
    ExternalSourceLeaseLostError,
    ExternalSourcePreferenceChanged,
    ExternalSourceSyncStateService,
    require_current_preference,
)
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.contracts import (
    ExternalSourceChunkingConfig,
    ExternalSourceSection,
    ParsedExternalSourceDocument,
)
from app.external_sources.html_markdown import html_to_markdown
from app.external_sources.references import (
    ExternalSourceReferenceCatalog,
    extract_wikipedia_link_occurrences,
    resolve_document_links,
)
from app.external_sources.indexing import (
    external_source_content_hash,
    external_source_document_is_fresh,
    external_source_embedding_fingerprint,
    prepare_external_source_document,
    publish_prepared_external_source_document,
)
from app.external_sources.models import ExternalSource, ExternalSourceDocument
from app.external_sources.repository import ExternalSourceRepository
from app.external_sources.wikipedia_zim import (
    KiwixWikipediaSnapshotProvider,
    PreparedWikipediaSnapshot,
    WikipediaNonArticleEntry,
    WikipediaSnapshotProvider,
)
from app.rag.embeddings import EmbeddingRuntime


WIKIPEDIA_SOURCE = ExternalSource.WIKIPEDIA
_HEADING_RE = re.compile(r"(?m)^(?P<marks>#{1,6})[ \t]+(?P<title>.+?)\s*$")


class WikipediaExternalSourceSynchronizer:
    """Enumerate one verified snapshot and publish only stale documents."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        settings: Settings,
        embedding_runtime: EmbeddingRuntime,
        snapshot_provider: WikipediaSnapshotProvider | None = None,
        after_document: Callable[[str], None] | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self.embedding_runtime = embedding_runtime
        self.snapshot_provider = snapshot_provider or KiwixWikipediaSnapshotProvider(
            settings
        )
        self.after_document = after_document

    async def synchronize_admitted(
        self,
        *,
        lease_token: UUID,
        preference_version: int,
    ) -> None:
        snapshot: PreparedWikipediaSnapshot | None = None
        try:
            await self._heartbeat_and_require_preference(
                lease_token, preference_version
            )
            async with self.session_factory() as session:
                previous_checkpoint = await ExternalSourceRepository(
                    session
                ).current_commit(WIKIPEDIA_SOURCE)
            prepare_task = asyncio.create_task(
                asyncio.to_thread(
                    self.snapshot_provider.prepare,
                    previous_checkpoint,
                )
            )
            try:
                snapshot = await asyncio.shield(prepare_task)
            except asyncio.CancelledError:
                # A thread cannot be force-cancelled. Rejoin it so any verified
                # job candidate can be removed by the ordinary snapshot cleanup.
                with suppress(Exception):
                    snapshot = await prepare_task
                raise
            assert snapshot is not None
            await self._publish_snapshot(
                snapshot,
                lease_token=lease_token,
                preference_version=preference_version,
            )
        except ExternalSourcePreferenceChanged:
            await self._record_stopped(lease_token)
            raise
        except ExternalSourceLeaseLostError:
            raise
        except asyncio.CancelledError:
            with suppress(ExternalSourceLeaseLostError):
                await asyncio.shield(
                    self._record_failure(lease_token, "wikipedia_sync_cancelled")
                )
            raise
        except Exception:
            with suppress(ExternalSourceLeaseLostError):
                await self._record_failure(lease_token, "wikipedia_sync_failed")
            raise
        finally:
            if snapshot is not None:
                await asyncio.to_thread(snapshot.cleanup)

    async def _publish_snapshot(
        self,
        snapshot: PreparedWikipediaSnapshot,
        *,
        lease_token: UUID,
        preference_version: int,
    ) -> None:
        fingerprint = external_source_embedding_fingerprint(self.settings)
        chunking_config = ExternalSourceChunkingConfig(
            soft_min_chars=self.settings.external_source_chunk_soft_min_chars,
            soft_max_chars=self.settings.external_source_chunk_soft_max_chars,
        )
        descriptors = await _run_archive_call(snapshot.reader.article_descriptors)
        reference_catalog = ExternalSourceReferenceCatalog()
        for descriptor in descriptors:
            reference_catalog.add(
                source="wikipedia",
                lookup=descriptor.path,
                title=descriptor.title,
                source_key=descriptor.path,
            )
            reference_catalog.add(
                source="wikipedia",
                lookup=descriptor.title,
                title=descriptor.title,
                source_key=descriptor.path,
            )
        admitted_keys: set[str] = set()
        for descriptor in descriptors:
            await self._heartbeat_and_require_preference(
                lease_token, preference_version
            )
            try:
                article = await _run_archive_call(
                    snapshot.reader.get_article, descriptor.path
                )
            except WikipediaNonArticleEntry:
                continue
            content_hash = external_source_content_hash(
                article.html,
                title=article.title,
                parser_inputs={
                    "reference_catalog": reference_catalog.fingerprint(),
                },
            )
            async with self.session_factory() as session:
                existing = await session.scalar(
                    select(ExternalSourceDocument)
                    .where(
                        ExternalSourceDocument.source == WIKIPEDIA_SOURCE.value,
                        ExternalSourceDocument.source_key == article.path,
                    )
                    .options(selectinload(ExternalSourceDocument.chunks))
                )
                fresh = external_source_document_is_fresh(
                    existing,
                    content_hash=content_hash,
                    upstream_revision=None,
                    embedding_fingerprint=fingerprint,
                )
            if not fresh:
                try:
                    document = wikipedia_article_to_document(
                        article.path,
                        article.title,
                        article.html,
                    )
                    document = resolve_document_links(document, reference_catalog)
                except WikipediaNonArticleEntry:
                    continue
                chunks = build_external_source_chunks(document, config=chunking_config)
                prepared = await prepare_external_source_document(
                    document,
                    chunks,
                    embedding_runtime=self.embedding_runtime,
                    settings=self.settings,
                    upstream_revision=None,
                    content_hash=content_hash,
                    between_batches=lambda: self._heartbeat_and_require_preference(
                        lease_token, preference_version
                    ),
                )
                await publish_prepared_external_source_document(
                    self.session_factory,
                    prepared,
                    source=WIKIPEDIA_SOURCE.value,
                    lease_token=lease_token,
                    preference_version=preference_version,
                )
            admitted_keys.add(article.path)
            if self.after_document is not None:
                self.after_document(article.path)

        async with self.session_factory() as session:
            stored_keys = set(
                await session.scalars(
                    select(ExternalSourceDocument.source_key).where(
                        ExternalSourceDocument.source == WIKIPEDIA_SOURCE.value
                    )
                )
            )
        for source_key in sorted(stored_keys - admitted_keys):
            await self._publish_removal(
                source_key,
                lease_token=lease_token,
                preference_version=preference_version,
            )
        await self._heartbeat_and_require_preference(lease_token, preference_version)
        await asyncio.to_thread(snapshot.promote)
        await self._record_success(
            lease_token,
            preference_version,
            snapshot.checkpoint,
        )

    async def _heartbeat_and_require_preference(
        self, lease_token: UUID, preference_version: int
    ) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                await require_current_preference(
                    session, WIKIPEDIA_SOURCE.value, preference_version
                )
                await ExternalSourceSyncStateService(session).heartbeat(
                    WIKIPEDIA_SOURCE.value, lease_token
                )

    async def _publish_removal(
        self,
        source_key: str,
        *,
        lease_token: UUID,
        preference_version: int,
    ) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                await require_current_preference(
                    session, WIKIPEDIA_SOURCE.value, preference_version
                )
                await ExternalSourceSyncStateService(session).heartbeat(
                    WIKIPEDIA_SOURCE.value, lease_token
                )
                await ExternalSourceRepository(session).delete_document(
                    WIKIPEDIA_SOURCE, source_key
                )

    async def _record_success(
        self, lease_token: UUID, preference_version: int, checkpoint: str
    ) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                await require_current_preference(
                    session, WIKIPEDIA_SOURCE.value, preference_version
                )
                await ExternalSourceSyncStateService(session).record_success(
                    WIKIPEDIA_SOURCE.value, lease_token, checkpoint
                )

    async def _record_failure(self, lease_token: UUID, error_code: str) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                await ExternalSourceSyncStateService(session).record_failure(
                    WIKIPEDIA_SOURCE.value, lease_token, error_code
                )

    async def _record_stopped(self, lease_token: UUID) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                await ExternalSourceSyncStateService(session).record_stopped(
                    WIKIPEDIA_SOURCE.value,
                    lease_token,
                    "preference_changed",
                )


def wikipedia_article_to_document(
    path: str,
    title: str,
    html: str,
) -> ParsedExternalSourceDocument:
    converted = html_to_markdown(html)
    if not converted.markdown:
        raise WikipediaNonArticleEntry("Wikipedia article has no readable content.")
    sections: list[ExternalSourceSection] = []
    headings = list(_HEADING_RE.finditer(converted.markdown))
    boundaries: list[tuple[int, int, int, str]] = []
    lead = converted.markdown[: headings[0].start() if headings else None].strip()
    if lead:
        lead_start = converted.markdown.find(lead)
        boundaries.append((lead_start, lead_start + len(lead), 0, "Introduction"))
    for index, heading in enumerate(headings):
        next_start = (
            headings[index + 1].start()
            if index + 1 < len(headings)
            else len(converted.markdown)
        )
        content = converted.markdown[heading.start() : next_start].strip()
        boundaries.append(
            (
                heading.start(),
                heading.start() + len(content),
                len(heading.group("marks")),
                " ".join(heading.group("title").split()),
            )
        )

    active_headings: list[tuple[int, str, str]] = []
    for start, end, level, stable_title in boundaries:
        while active_headings and active_headings[-1][0] >= level:
            active_headings.pop()
        key_digest = sha256(
            f"{len(sections)}\0{stable_title}".encode("utf-8")
        ).hexdigest()[:20]
        section_key = f"section:{key_digest}"
        heading_path = tuple(item[2] for item in active_headings) + (stable_title,)
        sections.append(
            ExternalSourceSection(
                key=section_key,
                kind="lead" if level == 0 else "section",
                title=stable_title,
                heading_path=heading_path,
                parent_key=active_headings[-1][1] if active_headings else None,
                ordinal=len(sections),
                start_offset=start,
                end_offset=end,
                content=converted.markdown[start:end],
            )
        )
        if level > 0:
            active_headings.append((level, section_key, stable_title))
    return ParsedExternalSourceDocument(
        source=WIKIPEDIA_SOURCE.value,
        source_key=path,
        title=" ".join(title.split()),
        canonical_url=canonical_wikipedia_url(path),
        raw_source=html,
        markdown=converted.markdown,
        sections=tuple(sections),
        link_occurrences=extract_wikipedia_link_occurrences(converted.markdown),
    )


def canonical_wikipedia_url(path: str) -> str:
    public_path = path.replace(" ", "_")
    return "https://en.wikipedia.org/wiki/" + quote(public_path, safe="/()_-'!,")


async def _run_archive_call[T](operation: Callable[..., T], *args: object) -> T:
    """Rejoin uncancellable reader threads before snapshot cleanup can unlink them."""

    task = asyncio.create_task(asyncio.to_thread(operation, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        with suppress(Exception):
            await task
        raise


__all__ = [
    "WikipediaExternalSourceSynchronizer",
    "canonical_wikipedia_url",
    "wikipedia_article_to_document",
]
