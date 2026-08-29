"""Bounded preparation and fenced publication from stored corpus snapshots."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum
from typing import cast
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.external_sources.background_sync import (
    ExternalSourceSyncStateService,
    require_current_preference,
)
from app.external_sources.catalog import stored_reference_catalog
from app.external_sources.chunking import (
    build_external_source_chunks,
    external_source_search_omission_policy,
)
from app.external_sources.contracts import (
    ExternalSourceChunkingConfig,
    ExternalSourceSearchChunk as ExternalSourceChunkDraft,
    ExternalSourceSection as ExternalSourceSectionDraft,
    ParsedExternalSourceDocument,
)
from app.external_sources.display_markdown import (
    render_external_source_display_markdown,
)
from app.external_sources.indexing import (
    RETAINED_DEVELOPMENT_PIPELINE_V2_FINGERPRINT,
    ExternalSourceDocumentPreparation,
    ExternalSourceEmbeddingDiagnostics,
    ExternalSourcePipelineMigration,
    ExternalSourcePipelineRevisions,
    ExternalSourcePreparationGroupBounds,
    ExternalSourcePreparationGroupResources,
    ExternalSourcePreparationLimit,
    ExternalSourcePublicationExpectation,
    ExternalSourcePublicationRaceError,
    PreparedExternalSourceDocument,
    external_source_document_is_fresh,
    external_source_preparation_group_admission,
    external_source_publication_expectation,
    external_source_publication_expectation_matches,
    prepare_external_source_documents,
    translate_retained_development_v2_fingerprint,
)
from app.external_sources.models import ExternalSource, ExternalSourceDocument
from app.external_sources.references import (
    ExternalSourceReferenceCatalog,
    extract_nlab_link_occurrences,
    extract_stacks_link_occurrences,
    resolve_document_links,
)
from app.external_sources.repository import ExternalSourceRepository
from app.rag.embeddings import EmbeddingRuntime


Heartbeat = Callable[[], Awaitable[None]]
OverTargetReporter = Callable[["StoredProjectionOverTarget"], None]


@dataclass(frozen=True, slots=True)
class StoredProjectionOverTarget:
    """Content-free diagnostic for one best-effort stored document."""

    source_key: str
    exceeded_categories: tuple[ExternalSourcePreparationLimit, ...]
    resources: ExternalSourcePreparationGroupResources


@dataclass(frozen=True, slots=True)
class StoredProjectionRunResult:
    changed_documents: int = 0
    completed_documents: int = 0
    retained_chunks: int = 0
    vectors_reused: int = 0
    vectors_computed: int = 0
    diagnostics: ExternalSourceEmbeddingDiagnostics = (
        ExternalSourceEmbeddingDiagnostics()
    )
    over_target: tuple[StoredProjectionOverTarget, ...] = ()


class StoredDependencyPublicationResult(Enum):
    PUBLISHED = "published"
    SUPERSEDED = "superseded"


class _StoredPublicationMode(Enum):
    MIGRATION = "migration"
    DEPENDENCY_REPAIR = "dependency_repair"


class StoredDependencySnapshotIncompatible(RuntimeError):
    """A stale owner cannot safely be repaired without reading its source blob."""


@dataclass(frozen=True, slots=True)
class _StoredCandidate:
    preparation: ExternalSourceDocumentPreparation
    expectation: ExternalSourcePublicationExpectation
    observed_stale_generation: int | None = None


def preparation_group_bounds(
    settings: Settings,
) -> ExternalSourcePreparationGroupBounds:
    return ExternalSourcePreparationGroupBounds(
        max_documents=settings.external_source_embedding_group_max_documents,
        max_input_chars=settings.external_source_embedding_group_max_input_chars,
        max_missing_chunks=settings.external_source_embedding_group_max_missing_chunks,
        max_vector_bytes=settings.external_source_embedding_group_max_vector_bytes,
    )


async def stored_dependency_inputs_are_compatible(
    session_factory: async_sessionmaker[AsyncSession],
    source: ExternalSource,
    source_keys: tuple[str, ...],
    *,
    index_fingerprint: str,
) -> bool:
    """Use a cheap row preflight; complete graphs are loaded only at admission."""

    if not source_keys:
        return True
    async with session_factory() as session:
        rows = tuple(
            (
                await session.execute(
                    select(
                        ExternalSourceDocument.source_key,
                        ExternalSourceDocument.index_fingerprint,
                    ).where(
                        ExternalSourceDocument.source == source.value,
                        ExternalSourceDocument.source_key.in_(source_keys),
                    )
                )
            ).tuples()
        )
    return len(rows) == len(source_keys) and all(
        fingerprint == index_fingerprint for _source_key, fingerprint in rows
    )


async def migrate_stored_projection(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    source: ExternalSource,
    revisions: ExternalSourcePipelineRevisions,
    migration: ExternalSourcePipelineMigration,
    settings: Settings,
    embedding_runtime: EmbeddingRuntime,
    lease_token: UUID,
    preference_version: int,
    heartbeat: Heartbeat,
    expected_prior_fingerprint: str,
    retained_v2: bool = False,
    report_over_target: OverTargetReporter | None = None,
) -> StoredProjectionRunResult:
    """Migrate all stored derived projections through bounded shared inference."""

    async with session_factory() as read_session:
        catalog = await stored_reference_catalog(read_session)
        source_keys = tuple(
            await read_session.scalars(
                select(ExternalSourceDocument.source_key)
                .where(ExternalSourceDocument.source == source.value)
                .order_by(ExternalSourceDocument.source_key)
            )
        )
    chunking_config = _chunking_config(settings)

    async def read_candidate(
        source_key: str, _generation: int | None
    ) -> _StoredCandidate | None:
        return await _read_migration_candidate(
            session_factory,
            source=source,
            source_key=source_key,
            catalog=catalog,
            revisions=revisions,
            migration=migration,
            settings=settings,
            chunking_config=chunking_config,
            expected_prior_fingerprint=expected_prior_fingerprint,
            retained_v2=retained_v2,
        )

    return await _run_stored_candidates(
        session_factory,
        source=source,
        candidate_keys=tuple((source_key, None) for source_key in source_keys),
        read_candidate=read_candidate,
        settings=settings,
        embedding_runtime=embedding_runtime,
        lease_token=lease_token,
        preference_version=preference_version,
        heartbeat=heartbeat,
        publication_mode=_StoredPublicationMode.MIGRATION,
        report_over_target=report_over_target,
    )


async def repair_stored_dependencies_pass(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    source: ExternalSource,
    stale_generations: dict[str, int],
    revisions: ExternalSourcePipelineRevisions,
    settings: Settings,
    embedding_runtime: EmbeddingRuntime,
    lease_token: UUID,
    preference_version: int,
    heartbeat: Heartbeat,
    report_over_target: OverTargetReporter | None = None,
) -> StoredProjectionRunResult:
    """Prepare and independently publish one deterministic stale-owner pass."""

    async with session_factory() as read_session:
        catalog = await stored_reference_catalog(read_session)
    async def read_candidate(
        source_key: str, generation: int | None
    ) -> _StoredCandidate:
        if generation is None:
            raise RuntimeError("Stored dependency repair requires a generation.")
        return await _read_dependency_candidate(
            session_factory,
            source=source,
            source_key=source_key,
            generation=generation,
            catalog=catalog,
            revisions=revisions,
            settings=settings,
        )

    return await _run_stored_candidates(
        session_factory,
        source=source,
        candidate_keys=tuple(sorted(stale_generations.items())),
        read_candidate=read_candidate,
        settings=settings,
        embedding_runtime=embedding_runtime,
        lease_token=lease_token,
        preference_version=preference_version,
        heartbeat=heartbeat,
        publication_mode=_StoredPublicationMode.DEPENDENCY_REPAIR,
        report_over_target=report_over_target,
    )


async def _run_stored_candidates(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    source: ExternalSource,
    candidate_keys: tuple[tuple[str, int | None], ...],
    read_candidate: Callable[[str, int | None], Awaitable[_StoredCandidate | None]],
    settings: Settings,
    embedding_runtime: EmbeddingRuntime,
    lease_token: UUID,
    preference_version: int,
    heartbeat: Heartbeat,
    publication_mode: _StoredPublicationMode,
    report_over_target: OverTargetReporter | None,
) -> StoredProjectionRunResult:
    """Run the one bounded admission lifecycle for stored projection work."""

    group: list[_StoredCandidate] = []
    result = StoredProjectionRunResult()

    async def flush() -> None:
        nonlocal result
        if not group:
            return
        admitted = tuple(group)
        flushed = await _prepare_and_publish_group(
            session_factory,
            source=source,
            candidates=admitted,
            settings=settings,
            embedding_runtime=embedding_runtime,
            lease_token=lease_token,
            preference_version=preference_version,
            heartbeat=heartbeat,
            publication_mode=publication_mode,
        )
        group.clear()
        result = _merge_results(
            result,
            flushed,
        )

    bounds = preparation_group_bounds(settings)
    for source_key, generation in candidate_keys:
        await heartbeat()
        candidate = await read_candidate(source_key, generation)
        if candidate is None:
            result = _merge_results(
                result, StoredProjectionRunResult(completed_documents=1)
            )
            continue
        admission = external_source_preparation_group_admission(
            tuple(item.preparation for item in group),
            candidate.preparation,
            bounds=bounds,
            vector_dimensions=settings.pgvector_dimensions,
        )
        if admission.flush_before:
            # Do not retain the rejected document graph and vector snapshot while
            # the fitting group performs inference and publication.
            candidate = None
            await flush()
            candidate = await read_candidate(source_key, generation)
            if candidate is None:
                result = _merge_results(
                    result, StoredProjectionRunResult(completed_documents=1)
                )
                continue
            admission = external_source_preparation_group_admission(
                (),
                candidate.preparation,
                bounds=bounds,
                vector_dimensions=settings.pgvector_dimensions,
            )
        group.append(candidate)
        if admission.isolated_over_target:
            diagnostic = StoredProjectionOverTarget(
                source_key=source_key,
                exceeded_categories=admission.exceeded_categories,
                resources=admission.resources,
            )
            result = _merge_results(
                result, StoredProjectionRunResult(over_target=(diagnostic,))
            )
            if report_over_target is not None:
                report_over_target(diagnostic)
            await flush()
    await flush()
    return result


async def _read_dependency_candidate(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    source: ExternalSource,
    source_key: str,
    generation: int,
    catalog: ExternalSourceReferenceCatalog,
    revisions: ExternalSourcePipelineRevisions,
    settings: Settings,
) -> _StoredCandidate:
    async with session_factory() as session:
        record = await _load_stored_document(session, source, source_key)
        if record is None or record.index_fingerprint != revisions.serialize():
            raise StoredDependencySnapshotIncompatible(
                "Stored dependency repair lost its compatible snapshot."
            )
        document = _stored_projection_document(record, catalog)
        omission_policy = external_source_search_omission_policy(document)
        if not external_source_document_is_fresh(
            record,
            content_hash=record.content_hash,
            index_fingerprint=revisions.serialize(),
            allow_empty=omission_policy is not None,
        ):
            raise StoredDependencySnapshotIncompatible(
                "Stored dependency repair lost its compatible snapshot."
            )
        chunks = build_external_source_chunks(
            document, config=_chunking_config(settings)
        )
        expectation = external_source_publication_expectation(record)
        reusable_embeddings = reusable_chunk_embeddings(
            expectation,
            chunks,
            revisions,
            expected_dimensions=settings.pgvector_dimensions,
        )
        return _StoredCandidate(
            preparation=ExternalSourceDocumentPreparation(
                document=document,
                chunks=chunks,
                content_hash=record.content_hash,
                index_fingerprint=revisions.serialize(),
                reusable_embeddings=reusable_embeddings,
                retained_stored_vector_count=expectation.stored_vector_count,
            ),
            expectation=expectation,
            observed_stale_generation=generation,
        )


async def _read_migration_candidate(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    source: ExternalSource,
    source_key: str,
    catalog: ExternalSourceReferenceCatalog,
    revisions: ExternalSourcePipelineRevisions,
    migration: ExternalSourcePipelineMigration,
    settings: Settings,
    chunking_config: ExternalSourceChunkingConfig,
    expected_prior_fingerprint: str,
    retained_v2: bool,
) -> _StoredCandidate | None:
    target_fingerprint = revisions.serialize()
    async with session_factory() as session:
        record = await _load_stored_document(session, source, source_key)
        if record is None or record.index_fingerprint == target_fingerprint:
            return None
        retained_v2_document = bool(
            retained_v2
            and record.index_fingerprint == RETAINED_DEVELOPMENT_PIPELINE_V2_FINGERPRINT
        )
        if (
            record.index_fingerprint != expected_prior_fingerprint
            and not retained_v2_document
        ):
            raise RuntimeError(
                "Stored projection migration found a mixed document fingerprint "
                "outside its exact migration scope."
            )
        prior = (
            translate_retained_development_v2_fingerprint(
                record.index_fingerprint, settings
            )
            if retained_v2_document
            else ExternalSourcePipelineRevisions.parse(record.index_fingerprint)
        )
        if prior is None or (prior.parser, prior.resolution) != (
            revisions.parser,
            revisions.resolution,
        ):
            raise RuntimeError(
                "Stored projection migration found incompatible canonical or "
                "model-projection revisions."
            )
        document = _stored_projection_document(record, catalog)
        stored_chunks = tuple(
            sorted(
                record.chunks,
                key=lambda chunk: (
                    chunk.start_offset,
                    chunk.end_offset,
                    chunk.chunk_key,
                ),
            )
        )
        chunks = tuple(_stored_chunk_draft(record, chunk) for chunk in stored_chunks)
        if migration.model_projection:
            chunks = build_external_source_chunks(document, config=chunking_config)
        elif migration.display:
            rebuilt = build_external_source_chunks(document, config=chunking_config)
            chunks = display_only_chunk_projection(
                record, document, stored_chunks, rebuilt
            )
        expectation = external_source_publication_expectation(record)
        reusable_embeddings = reusable_chunk_embeddings(
            expectation,
            chunks,
            revisions,
            expected_dimensions=settings.pgvector_dimensions,
            previous_revisions=prior,
        )
        return _StoredCandidate(
            preparation=ExternalSourceDocumentPreparation(
                document=document,
                chunks=chunks,
                content_hash=record.content_hash,
                index_fingerprint=target_fingerprint,
                reusable_embeddings=reusable_embeddings,
                retained_stored_vector_count=expectation.stored_vector_count,
            ),
            expectation=expectation,
        )


async def _prepare_and_publish_group(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    source: ExternalSource,
    candidates: tuple[_StoredCandidate, ...],
    settings: Settings,
    embedding_runtime: EmbeddingRuntime,
    lease_token: UUID,
    preference_version: int,
    heartbeat: Heartbeat,
    publication_mode: _StoredPublicationMode,
) -> StoredProjectionRunResult:
    batch = await prepare_external_source_documents(
        tuple(candidate.preparation for candidate in candidates),
        embedding_runtime=embedding_runtime,
        settings=settings,
        between_batches=heartbeat,
    )
    changed = 0
    retained_chunks = 0
    vectors_reused = 0
    vectors_computed = 0
    publication_race: ExternalSourcePublicationRaceError | None = None
    for candidate, prepared in zip(candidates, batch.documents, strict=True):
        try:
            if publication_mode is _StoredPublicationMode.DEPENDENCY_REPAIR:
                publication = await publish_stored_dependency_repair(
                    session_factory,
                    source=source,
                    prepared=prepared,
                    expectation=candidate.expectation,
                    lease_token=lease_token,
                    preference_version=preference_version,
                    observed_stale_generation=cast(
                        int, candidate.observed_stale_generation
                    ),
                )
                if publication is StoredDependencyPublicationResult.SUPERSEDED:
                    continue
            else:
                await publish_stored_projection_migration(
                    session_factory,
                    source=source,
                    prepared=prepared,
                    expectation=candidate.expectation,
                    lease_token=lease_token,
                    preference_version=preference_version,
                )
        except ExternalSourcePublicationRaceError as error:
            publication_race = publication_race or error
            continue
        changed += 1
        retained_chunks += len(prepared.chunks)
        vectors_reused += prepared.vectors_reused
        vectors_computed += prepared.vectors_computed
    if publication_race is not None:
        raise publication_race
    return StoredProjectionRunResult(
        changed_documents=changed,
        completed_documents=len(candidates),
        retained_chunks=retained_chunks,
        vectors_reused=vectors_reused,
        vectors_computed=vectors_computed,
        diagnostics=batch.diagnostics,
    )


async def publish_stored_projection_migration(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    source: ExternalSource,
    prepared: PreparedExternalSourceDocument,
    expectation: ExternalSourcePublicationExpectation,
    lease_token: UUID,
    preference_version: int,
) -> None:
    """Fence and replace only the stored chunk/vector projection."""

    async with session_factory() as session:
        async with session.begin():
            repository = ExternalSourceRepository(session)
            await repository.lock_projection_publication()
            await require_current_preference(session, source.value, preference_version)
            await ExternalSourceSyncStateService(session).require_lease(
                source.value, lease_token
            )
            current = await repository.load_document_for_publication(
                source, prepared.document.source_key
            )
            if current is None or not external_source_publication_expectation_matches(
                current, expectation
            ):
                raise ExternalSourcePublicationRaceError(
                    "Stored external-source inputs changed while preparing their "
                    "projection."
                )
            await repository.replace_document_chunks(
                current,
                prepared.chunks,
                embeddings=prepared.embeddings,
                index_fingerprint=prepared.index_fingerprint,
            )


async def publish_stored_dependency_repair(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    source: ExternalSource,
    prepared: PreparedExternalSourceDocument,
    expectation: ExternalSourcePublicationExpectation,
    lease_token: UUID,
    preference_version: int,
    observed_stale_generation: int,
) -> StoredDependencyPublicationResult:
    """Fence one repair and preserve its exact stale generation."""

    async with session_factory() as session:
        async with session.begin():
            repository = ExternalSourceRepository(session)
            await repository.lock_projection_publication()
            await require_current_preference(session, source.value, preference_version)
            await ExternalSourceSyncStateService(session).require_lease(
                source.value, lease_token
            )
            current = await repository.load_document_for_publication(
                source, prepared.document.source_key
            )
            if current is None:
                raise RuntimeError(
                    "Stored document disappeared during dependency repair."
                )
            if not external_source_publication_expectation_matches(
                current, expectation
            ):
                raise ExternalSourcePublicationRaceError(
                    "Stored external-source inputs changed while preparing their "
                    "projection."
                )
            if not await repository.has_exact_projection_stale_generation(
                source,
                prepared.document.source_key,
                observed_stale_generation,
            ):
                return StoredDependencyPublicationResult.SUPERSEDED
            await repository.replace_document_resolution_projection(
                current,
                prepared.document,
                prepared.chunks,
                embeddings=prepared.embeddings,
                index_fingerprint=prepared.index_fingerprint,
            )
            if not await repository.clear_projection_stale(
                source,
                prepared.document.source_key,
                observed_stale_generation,
            ):
                raise RuntimeError(
                    "Admitted external-source stale generation disappeared."
                )
            return StoredDependencyPublicationResult.PUBLISHED


async def _load_stored_document(
    session: AsyncSession, source: ExternalSource, source_key: str
) -> ExternalSourceDocument | None:
    return await session.scalar(
        select(ExternalSourceDocument)
        .where(
            ExternalSourceDocument.source == source.value,
            ExternalSourceDocument.source_key == source_key,
        )
        .options(
            selectinload(ExternalSourceDocument.sections),
            selectinload(ExternalSourceDocument.chunks),
        )
    )


def _chunking_config(settings: Settings) -> ExternalSourceChunkingConfig:
    return ExternalSourceChunkingConfig(
        soft_min_chars=settings.external_source_chunk_soft_min_chars,
        soft_max_chars=settings.external_source_chunk_soft_max_chars,
    )


def _stored_projection_document(
    record: ExternalSourceDocument,
    catalog: ExternalSourceReferenceCatalog,
) -> ParsedExternalSourceDocument:
    """Rehydrate only parser-owned facts required by derived projections."""

    sections = tuple(
        ExternalSourceSectionDraft(
            key=section.section_key,
            kind=section.kind,
            title=section.title or "",
            heading_path=tuple(section.heading_path),
            parent_key=section.parent_key,
            ordinal=section.ordinal,
            start_offset=section.start_offset,
            end_offset=section.end_offset,
            content=record.markdown[section.start_offset : section.end_offset],
            tag=section.tag,
            label=section.label,
            linked_section_keys=tuple(section.linked_section_keys),
        )
        for section in sorted(record.sections, key=lambda item: item.ordinal)
    )
    if record.source == ExternalSource.NLAB.value:
        occurrences = extract_nlab_link_occurrences(record.markdown)
    elif record.source == ExternalSource.STACKS.value:
        occurrences = extract_stacks_link_occurrences(record.markdown)
    else:
        raise ValueError(
            f"Stored projection migration does not support {record.source!r}."
        )
    document = ParsedExternalSourceDocument(
        source=record.source,
        source_key=record.source_key,
        title=record.title,
        canonical_url=record.canonical_url,
        raw_source=record.markdown,
        markdown=record.markdown,
        sections=sections,
        link_occurrences=occurrences,
    )
    return resolve_document_links(document, catalog)


def _stored_chunk_draft(
    record: ExternalSourceDocument, stored: object
) -> ExternalSourceChunkDraft:
    return ExternalSourceChunkDraft(
        chunk_key=cast(str, getattr(stored, "chunk_key")),
        represented_section_keys=tuple(
            cast(list[str], getattr(stored, "represented_section_keys"))
        ),
        kind=cast(str, getattr(stored, "kind")),
        heading_path=tuple(cast(list[str], getattr(stored, "heading_path"))),
        canonical_text=record.markdown[
            cast(int, getattr(stored, "start_offset")) : cast(
                int, getattr(stored, "end_offset")
            )
        ],
        model_text=cast(str, getattr(stored, "model_text")),
        display_markdown=cast(str, getattr(stored, "display_markdown")),
        search_text=cast(str, getattr(stored, "search_text")),
        start_offset=cast(int, getattr(stored, "start_offset")),
        end_offset=cast(int, getattr(stored, "end_offset")),
    )


def display_only_chunk_projection(
    record: ExternalSourceDocument,
    document: ParsedExternalSourceDocument,
    stored_chunks: tuple[object, ...],
    rebuilt: tuple[ExternalSourceChunkDraft, ...],
) -> tuple[ExternalSourceChunkDraft, ...]:
    """Accept only display changes or removal of now-invisible chunks."""

    stored_by_key = {getattr(chunk, "chunk_key"): chunk for chunk in stored_chunks}
    rebuilt_keys = {chunk.chunk_key for chunk in rebuilt}
    for removed in stored_by_key.values():
        if getattr(removed, "chunk_key") in rebuilt_keys:
            continue
        start_offset = cast(int, getattr(removed, "start_offset"))
        end_offset = cast(int, getattr(removed, "end_offset"))
        canonical_text = record.markdown[start_offset:end_offset]
        display = render_external_source_display_markdown(
            record.source,
            canonical_text,
            start_offset,
            document.link_occurrences,
        )
        if display.strip():
            raise RuntimeError(
                "Display-only migration attempted to remove a visible chunk."
            )
    projected: list[ExternalSourceChunkDraft] = []
    for candidate in rebuilt:
        stored = stored_by_key.get(candidate.chunk_key)
        if stored is None:
            raise RuntimeError(
                "Display-only migration attempted to add a model-visible chunk."
            )
        prior = _stored_chunk_draft(record, stored)
        if (
            prior.represented_section_keys,
            prior.kind,
            prior.heading_path,
            prior.canonical_text,
            prior.start_offset,
            prior.end_offset,
        ) != (
            candidate.represented_section_keys,
            candidate.kind,
            candidate.heading_path,
            candidate.canonical_text,
            candidate.start_offset,
            candidate.end_offset,
        ):
            raise RuntimeError(
                "Display-only migration changed a model-owned chunk input."
            )
        projected.append(
            ExternalSourceChunkDraft(
                chunk_key=prior.chunk_key,
                represented_section_keys=prior.represented_section_keys,
                kind=prior.kind,
                heading_path=prior.heading_path,
                canonical_text=prior.canonical_text,
                model_text=prior.model_text,
                display_markdown=candidate.display_markdown,
                search_text=prior.search_text,
                start_offset=prior.start_offset,
                end_offset=prior.end_offset,
                references=prior.references,
                is_oversized=prior.is_oversized,
                diagnostics=prior.diagnostics,
            )
        )
    return tuple(projected)


def reusable_chunk_embeddings(
    expectation: ExternalSourcePublicationExpectation | None,
    chunks: tuple[ExternalSourceChunkDraft, ...],
    revisions: ExternalSourcePipelineRevisions,
    *,
    expected_dimensions: int | None = None,
    previous_revisions: ExternalSourcePipelineRevisions | None = None,
) -> tuple[tuple[float, ...] | None, ...] | None:
    """Reuse vectors exactly when their model-visible chunk input is unchanged."""

    if expectation is None:
        return None
    previous = previous_revisions or ExternalSourcePipelineRevisions.parse(
        expectation.index_fingerprint
    )
    if previous is None or previous.embeddings != revisions.embeddings:
        return tuple(None for _chunk in chunks)
    stored_by_key = {stored.chunk_key: stored for stored in expectation.stored_inputs}
    if len(stored_by_key) != len(expectation.stored_inputs):
        raise RuntimeError("Stored external-source chunk keys are not unique.")
    vectors: list[tuple[float, ...] | None] = []
    for chunk in chunks:
        stored = stored_by_key.get(chunk.chunk_key)
        if stored is None or stored.model_text != chunk.model_text:
            vectors.append(None)
            continue
        vector = stored.embedding
        if vector is None:
            vectors.append(None)
            continue
        if expected_dimensions is not None and len(vector) != expected_dimensions:
            vectors.append(None)
            continue
        vectors.append(vector)
    return tuple(vectors)


def _merge_results(
    left: StoredProjectionRunResult, right: StoredProjectionRunResult
) -> StoredProjectionRunResult:
    return StoredProjectionRunResult(
        changed_documents=left.changed_documents + right.changed_documents,
        completed_documents=left.completed_documents + right.completed_documents,
        retained_chunks=left.retained_chunks + right.retained_chunks,
        vectors_reused=left.vectors_reused + right.vectors_reused,
        vectors_computed=left.vectors_computed + right.vectors_computed,
        diagnostics=ExternalSourceEmbeddingDiagnostics(
            inference_call_count=(
                left.diagnostics.inference_call_count
                + right.diagnostics.inference_call_count
            ),
            requested_vector_count=(
                left.diagnostics.requested_vector_count
                + right.diagnostics.requested_vector_count
            ),
            effective_batch_sizes=(
                left.diagnostics.effective_batch_sizes
                + right.diagnostics.effective_batch_sizes
            ),
            oversized_single_item_batches=(
                left.diagnostics.oversized_single_item_batches
                + right.diagnostics.oversized_single_item_batches
            ),
        ),
        over_target=left.over_target + right.over_target,
    )


__all__ = [
    "StoredDependencyPublicationResult",
    "StoredDependencySnapshotIncompatible",
    "StoredProjectionOverTarget",
    "StoredProjectionRunResult",
    "display_only_chunk_projection",
    "migrate_stored_projection",
    "preparation_group_bounds",
    "publish_stored_dependency_repair",
    "publish_stored_projection_migration",
    "repair_stored_dependencies_pass",
    "reusable_chunk_embeddings",
    "stored_dependency_inputs_are_compatible",
]
