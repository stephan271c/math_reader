"""Content-incremental publication of worker-owned Wikipedia ZIM snapshots."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from contextlib import suppress
from hashlib import sha256
from urllib.parse import quote
from uuid import UUID

from billiard.exceptions import SoftTimeLimitExceeded
from sqlalchemy import exists, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.external_sources.background_sync import (
    ExternalSourceLeaseLostError,
    ExternalSourcePreferenceChanged,
    ExternalSourceSyncStateService,
    require_current_preference,
)
from app.external_sources.catalog import (
    add_wikipedia_identities,
    stored_reference_catalog,
)
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.contracts import (
    ExternalSourceChunkingConfig,
    ExternalSourceSection,
    ParsedExternalSourceDocument,
)
from app.external_sources.html_markdown import html_to_markdown
from app.external_sources.execution import ExternalSourceExecution
from app.external_sources.indexing import (
    ExternalSourceIndexState,
    external_source_content_hash,
    external_source_index_state_is_fresh,
    wikipedia_pipeline_revisions,
    external_source_publication_expectation,
    prepare_external_source_document,
    publish_external_source_projection_metadata,
    publish_prepared_external_source_document,
)
from app.external_sources.models import (
    ExternalSource,
    ExternalSourceDocument,
    ExternalSourceProjectionStale,
    ExternalSourceSearchChunk,
    ExternalSourceSyncState,
)
from app.external_sources.stored_projection import reusable_chunk_embeddings
from app.external_sources.workspace import (
    external_source_workspace_lock,
    run_workspace_call,
)
from app.external_sources.references import (
    extract_wikipedia_link_occurrences,
    resolve_document_links,
    resolved_projection_fingerprint,
)
from app.external_sources.repository import ExternalSourceRepository
from app.external_sources.wikipedia_sample import LocalWikipediaSampleProvider
from app.external_sources.wikipedia_zim import (
    KiwixWikipediaSnapshotProvider,
    PreparedWikipediaSnapshot,
    WikipediaArticleAdmissionError,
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
        self.snapshot_provider = snapshot_provider or (
            LocalWikipediaSampleProvider(settings.external_source_wikipedia_sample_path)
            if settings.external_source_wikipedia_sample_path is not None
            else KiwixWikipediaSnapshotProvider(settings)
        )
        self.after_document = after_document

    async def synchronize_admitted(
        self,
        *,
        lease_token: UUID,
        preference_version: int,
    ) -> None:
        archive_path = self.settings.external_source_wikipedia_zim_path
        lock_path = (
            archive_path.with_name(f".{archive_path.name}.lock")
            if archive_path is not None
            else self.settings.external_source_corpora_dir / ".wikipedia.lock"
        )
        async with ExternalSourceExecution(
            WIKIPEDIA_SOURCE.value,
            lease_token,
            preference_version,
            settings=self.settings,
            session_factory=self.session_factory,
        ):
            try:
                async with external_source_workspace_lock(lock_path):
                    await self._synchronize_admitted_locked(
                        lease_token=lease_token, preference_version=preference_version
                    )
            except ExternalSourcePreferenceChanged:
                await self._record_stopped(lease_token)
                raise
            except ExternalSourceLeaseLostError:
                raise
            except (asyncio.CancelledError, SoftTimeLimitExceeded):
                with suppress(ExternalSourceLeaseLostError):
                    await asyncio.shield(
                        self._record_stopped(lease_token, "interrupted")
                    )
                raise
            except Exception:
                with suppress(ExternalSourceLeaseLostError):
                    await self._record_failure(lease_token, "wikipedia_sync_failed")
                raise

    async def _synchronize_admitted_locked(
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

            def prepare_snapshot() -> None:
                nonlocal snapshot
                # Retain the result even if completion races task cancellation,
                # so cleanup still owns the prepared reader and artifact.
                snapshot = self.snapshot_provider.prepare(previous_checkpoint)

            await run_workspace_call(prepare_snapshot)
            assert snapshot is not None
            await self._publish_snapshot(
                snapshot,
                lease_token=lease_token,
                preference_version=preference_version,
            )
        finally:
            if snapshot is not None:
                await run_workspace_call(snapshot.cleanup)

    async def _publish_snapshot(
        self,
        snapshot: PreparedWikipediaSnapshot,
        *,
        lease_token: UUID,
        preference_version: int,
    ) -> None:
        revisions = wikipedia_pipeline_revisions(self.settings)
        # HTML conversion and relative-link support are Wikipedia-specific.
        # Updating them must reconcile Wikipedia without rebuilding the Git corpora.
        fingerprint = revisions.serialize()
        chunking_config = ExternalSourceChunkingConfig(
            soft_min_chars=self.settings.external_source_chunk_soft_min_chars,
            soft_max_chars=self.settings.external_source_chunk_soft_max_chars,
        )
        async with self.session_factory() as session:
            state = await session.get(ExternalSourceSyncState, WIKIPEDIA_SOURCE.value)
            stale_documents = await ExternalSourceRepository(
                session
            ).projection_stale_documents(WIKIPEDIA_SOURCE)
        full_reconciliation = bool(
            state is None
            or state.upstream_commit != snapshot.checkpoint
            or state.reconciliation_incomplete
            or state.completed_index_fingerprint != fingerprint
        )
        if not full_reconciliation:
            await self._publish_targeted_snapshot(
                snapshot,
                dict(stale_documents),
                fingerprint=fingerprint,
                chunking_config=chunking_config,
                lease_token=lease_token,
                preference_version=preference_version,
            )
            await self._finish_snapshot(
                snapshot,
                lease_token,
                preference_version,
                fingerprint,
                chunking_config,
            )
            return

        await self._mark_reconciliation_started(lease_token, preference_version)
        descriptors = await run_workspace_call(snapshot.reader.article_descriptors)
        observed_stale = dict(stale_documents)
        async with self.session_factory() as session:
            reference_catalog = await stored_reference_catalog(
                session,
                exclude_source=WIKIPEDIA_SOURCE,
            )
            stored_documents = await _stored_wikipedia_documents(session)

        incoming_keys: list[str] = []
        for descriptor in descriptors:
            await self._heartbeat_and_require_preference(
                lease_token, preference_version
            )
            try:
                article = await run_workspace_call(
                    snapshot.reader.get_article, descriptor.path
                )
            except WikipediaArticleAdmissionError:
                continue
            try:
                document = wikipedia_article_to_document(
                    article.path,
                    article.title,
                    article.html,
                )
            except WikipediaArticleAdmissionError:
                continue
            sections = tuple(
                (section.key, section.title) for section in document.sections
            )
            add_wikipedia_identities(
                reference_catalog,
                path=article.path,
                title=article.title,
                sections=sections,
            )
            incoming_keys.append(article.path)

        for source_key in incoming_keys:
            await self._heartbeat_and_require_preference(
                lease_token, preference_version
            )
            try:
                article = await run_workspace_call(
                    snapshot.reader.get_article, source_key
                )
            except WikipediaArticleAdmissionError:
                continue
            try:
                document = wikipedia_article_to_document(
                    article.path, article.title, article.html
                )
                document = resolve_document_links(document, reference_catalog)
            except WikipediaArticleAdmissionError:
                continue
            content_hash = external_source_content_hash(
                article.html,
                title=article.title,
                parser_inputs={
                    "resolved_projection": resolved_projection_fingerprint(document),
                },
            )
            existing = stored_documents.get(article.path)
            fresh = external_source_index_state_is_fresh(
                existing,
                content_hash=content_hash,
                index_fingerprint=fingerprint,
            )
            if not fresh:
                expectation = await _wikipedia_publication_expectation(
                    self.session_factory, source_key
                )
                chunks = build_external_source_chunks(document, config=chunking_config)
                prepared = await prepare_external_source_document(
                    document,
                    chunks,
                    embedding_runtime=self.embedding_runtime,
                    settings=self.settings,
                    content_hash=content_hash,
                    index_fingerprint=fingerprint,
                    reusable_embeddings=(
                        reusable_chunk_embeddings(
                            expectation,
                            chunks,
                            revisions,
                            expected_dimensions=self.settings.pgvector_dimensions,
                        )
                        if expectation.stored_vector_count
                        else None
                    ),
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
                    expected_existing=expectation,
                    observed_stale_generation=observed_stale.get(source_key),
                )
            else:
                await publish_external_source_projection_metadata(
                    self.session_factory,
                    document,
                    source=WIKIPEDIA_SOURCE.value,
                    lease_token=lease_token,
                    preference_version=preference_version,
                    observed_stale_generation=observed_stale.get(source_key),
                )
            if self.after_document is not None:
                self.after_document(article.path)

        admitted_keys = set(incoming_keys)
        stored_keys = set(stored_documents)
        for source_key in sorted(stored_keys - admitted_keys):
            await self._publish_removal(
                source_key,
                lease_token=lease_token,
                preference_version=preference_version,
                observed_stale_generation=observed_stale.get(source_key),
            )
        await self._heartbeat_and_require_preference(lease_token, preference_version)
        await run_workspace_call(snapshot.promote)
        await self._finish_snapshot(
            snapshot,
            lease_token,
            preference_version,
            fingerprint,
            chunking_config,
        )

    async def _finish_snapshot(
        self,
        snapshot: PreparedWikipediaSnapshot,
        lease_token: UUID,
        preference_version: int,
        fingerprint: str,
        chunking_config: ExternalSourceChunkingConfig,
    ) -> None:
        # Publication of later targets, removals, and concurrent other-source
        # updates can invalidate earlier owners. Settle their durable generations
        # against this same immutable snapshot before claiming upstream success.
        while not await self._record_success(
            lease_token, preference_version, snapshot.checkpoint, fingerprint
        ):
            async with self.session_factory() as session:
                stale = await ExternalSourceRepository(
                    session
                ).projection_stale_documents(WIKIPEDIA_SOURCE)
            await self._publish_targeted_snapshot(
                snapshot,
                dict(stale),
                fingerprint=fingerprint,
                chunking_config=chunking_config,
                lease_token=lease_token,
                preference_version=preference_version,
            )

    async def _publish_targeted_snapshot(
        self,
        snapshot: PreparedWikipediaSnapshot,
        stale_documents: dict[str, int],
        *,
        fingerprint: str,
        chunking_config: ExternalSourceChunkingConfig,
        lease_token: UUID,
        preference_version: int,
    ) -> None:
        async with self.session_factory() as session:
            catalog = await stored_reference_catalog(session)
            stored_documents = await _stored_wikipedia_documents(session)
        for source_key, generation in stale_documents.items():
            await self._heartbeat_and_require_preference(
                lease_token, preference_version
            )
            article = await run_workspace_call(snapshot.reader.get_article, source_key)
            document = resolve_document_links(
                wikipedia_article_to_document(
                    article.path, article.title, article.html
                ),
                catalog,
            )
            content_hash = external_source_content_hash(
                article.html,
                title=article.title,
                parser_inputs={
                    "resolved_projection": resolved_projection_fingerprint(document),
                },
            )
            fresh = external_source_index_state_is_fresh(
                stored_documents.get(source_key),
                content_hash=content_hash,
                index_fingerprint=fingerprint,
            )
            if fresh:
                await publish_external_source_projection_metadata(
                    self.session_factory,
                    document,
                    source=WIKIPEDIA_SOURCE.value,
                    lease_token=lease_token,
                    preference_version=preference_version,
                    observed_stale_generation=generation,
                )
            else:
                expectation = await _wikipedia_publication_expectation(
                    self.session_factory, source_key
                )
                chunks = build_external_source_chunks(document, config=chunking_config)
                prepared = await prepare_external_source_document(
                    document,
                    chunks,
                    embedding_runtime=self.embedding_runtime,
                    settings=self.settings,
                    content_hash=content_hash,
                    index_fingerprint=fingerprint,
                    reusable_embeddings=(
                        reusable_chunk_embeddings(
                            expectation,
                            chunks,
                            wikipedia_pipeline_revisions(self.settings),
                            expected_dimensions=self.settings.pgvector_dimensions,
                        )
                        if expectation.stored_vector_count
                        else None
                    ),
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
                    expected_existing=expectation,
                    observed_stale_generation=generation,
                )
            if self.after_document is not None:
                self.after_document(source_key)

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
        observed_stale_generation: int | None = None,
    ) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                repository = ExternalSourceRepository(session)
                await repository.lock_projection_publication()
                await require_current_preference(
                    session, WIKIPEDIA_SOURCE.value, preference_version
                )
                await ExternalSourceSyncStateService(session).heartbeat(
                    WIKIPEDIA_SOURCE.value, lease_token
                )
                await repository.delete_document(WIKIPEDIA_SOURCE, source_key)
                if observed_stale_generation is not None:
                    await repository.clear_projection_stale(
                        WIKIPEDIA_SOURCE,
                        source_key,
                        observed_stale_generation,
                    )

    async def _record_success(
        self,
        lease_token: UUID,
        preference_version: int,
        checkpoint: str,
        index_fingerprint: str,
    ) -> bool:
        async with self.session_factory() as session:
            async with session.begin():
                await ExternalSourceRepository(session).lock_projection_publication()
                await require_current_preference(
                    session, WIKIPEDIA_SOURCE.value, preference_version
                )
                pending = await session.scalar(
                    select(ExternalSourceProjectionStale.owner_source_key)
                    .where(
                        ExternalSourceProjectionStale.owner_source
                        == WIKIPEDIA_SOURCE.value
                    )
                    .limit(1)
                )
                if pending is not None:
                    return False
                await ExternalSourceSyncStateService(session).record_success(
                    WIKIPEDIA_SOURCE.value,
                    lease_token,
                    checkpoint,
                    index_fingerprint=index_fingerprint,
                )
                return True

    async def _mark_reconciliation_started(
        self, lease_token: UUID, preference_version: int
    ) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                await require_current_preference(
                    session, WIKIPEDIA_SOURCE.value, preference_version
                )
                await ExternalSourceSyncStateService(
                    session
                ).mark_reconciliation_started(WIKIPEDIA_SOURCE.value, lease_token)

    async def _record_failure(self, lease_token: UUID, error_code: str) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                await ExternalSourceSyncStateService(session).record_failure(
                    WIKIPEDIA_SOURCE.value, lease_token, error_code
                )

    async def _record_stopped(
        self, lease_token: UUID, reason: str = "preference_changed"
    ) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                await ExternalSourceSyncStateService(session).record_stopped(
                    WIKIPEDIA_SOURCE.value,
                    lease_token,
                    reason,
                )


def wikipedia_article_to_document(
    path: str,
    title: str,
    html: str,
) -> ParsedExternalSourceDocument:
    converted = html_to_markdown(html)
    if not converted.markdown:
        raise WikipediaArticleAdmissionError(
            "Wikipedia article has no readable content."
        )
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


async def _stored_wikipedia_documents(
    session: AsyncSession,
) -> dict[str, ExternalSourceIndexState]:
    has_chunks = exists(
        select(ExternalSourceSearchChunk.id).where(
            ExternalSourceSearchChunk.document_id == ExternalSourceDocument.id
        )
    )
    has_missing_embedding = exists(
        select(ExternalSourceSearchChunk.id).where(
            ExternalSourceSearchChunk.document_id == ExternalSourceDocument.id,
            ExternalSourceSearchChunk.embedding.is_(None),
        )
    )
    rows = await session.execute(
        select(
            ExternalSourceDocument.source_key,
            ExternalSourceDocument.content_hash,
            ExternalSourceDocument.index_fingerprint,
            has_chunks,
            ~has_missing_embedding,
        )
        .where(ExternalSourceDocument.source == WIKIPEDIA_SOURCE.value)
        .order_by(ExternalSourceDocument.source_key)
    )
    return {
        source_key: ExternalSourceIndexState(
            content_hash=content_hash,
            index_fingerprint=index_fingerprint,
            has_chunks=bool(stored_has_chunks),
            embeddings_complete=bool(embeddings_complete),
        )
        for (
            source_key,
            content_hash,
            index_fingerprint,
            stored_has_chunks,
            embeddings_complete,
        ) in rows
    }


async def _wikipedia_publication_expectation(
    session_factory: async_sessionmaker[AsyncSession], source_key: str
):
    async with session_factory() as session:
        record = await session.scalar(
            select(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source == WIKIPEDIA_SOURCE.value,
                ExternalSourceDocument.source_key == source_key,
            )
            .options(selectinload(ExternalSourceDocument.chunks))
        )
        return external_source_publication_expectation(record)


__all__ = [
    "WikipediaExternalSourceSynchronizer",
    "canonical_wikipedia_url",
    "wikipedia_article_to_document",
]
