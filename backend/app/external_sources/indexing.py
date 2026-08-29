"""Prepare external-source vectors outside transactions and publish atomically."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Literal, cast
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.external_sources.background_sync import (
    ExternalSourceSyncStateService,
    require_current_preference,
)
from app.external_sources.contracts import (
    ParsedExternalSourceDocument,
    ExternalSourceSearchChunk,
)
from app.external_sources.models import ExternalSourceDocument
from app.external_sources.display_markdown import (
    EXTERNAL_SOURCE_DISPLAY_MARKDOWN_CONTRACT_VERSION,
)
from app.external_sources.repository import (
    ExternalSourcePublicationMetrics,
    ExternalSourceRepository,
)
from app.rag.embeddings import EmbeddingRuntime
from doc_processing.retrieval.search_normalization import SEARCH_NORMALIZATION_PROFILE


EXTERNAL_SOURCE_PARSER_VERSION = "external-source-parser-v1"
EXTERNAL_SOURCE_RESOLUTION_VERSION = "external-source-resolution-v1"
EXTERNAL_SOURCE_CHUNKER_VERSION = "external-source-chunker-v2"
EXTERNAL_SOURCE_MODEL_RENDERER_VERSION = "external-source-model-renderer-v1"
EXTERNAL_SOURCE_PIPELINE_ENVELOPE_VERSION = "external-source-pipeline-v1"

# This exact unreleased fingerprint is the only v2 value admitted by the bounded
# retained-development-data migration. Ordinary synchronization must never
# interpret it (or any other unknown envelope) as permission for a broad rebuild.
RETAINED_DEVELOPMENT_PIPELINE_V2_FINGERPRINT = (
    "external-source-pipeline-v2;"
    "parser=da9e1179f39e811b;"
    "resolution=ec2b75b49fecb8e5;"
    "rendering=2a459d45d5a9a80e;"
    "embeddings=84eb4c79eaaa7135"
)


@dataclass(frozen=True, slots=True)
class ExternalSourcePipelineRevisions:
    """Independently bumpable revisions for persisted processing stages."""

    parser: str
    resolution: str
    model_projection: str
    display: str
    embeddings: str

    def serialize(self) -> str:
        return ";".join(
            (
                EXTERNAL_SOURCE_PIPELINE_ENVELOPE_VERSION,
                f"parser={self.parser}",
                f"resolution={self.resolution}",
                f"model_projection={self.model_projection}",
                f"display={self.display}",
                f"embeddings={self.embeddings}",
            )
        )

    @property
    def rendering(self) -> tuple[str, str]:
        """Compatibility view while callers move to the split projections."""

        return self.model_projection, self.display

    @classmethod
    def parse(cls, value: str | None) -> ExternalSourcePipelineRevisions | None:
        if value is None:
            return None
        fields = value.split(";")
        expected_names = (
            "parser",
            "resolution",
            "model_projection",
            "display",
            "embeddings",
        )
        if (
            len(fields) != len(expected_names) + 1
            or fields[0] != EXTERNAL_SOURCE_PIPELINE_ENVELOPE_VERSION
        ):
            raise ValueError("Unsupported external-source pipeline fingerprint.")
        revisions: list[str] = []
        for field, expected_name in zip(fields[1:], expected_names, strict=True):
            name, separator, revision = field.partition("=")
            if not separator or name != expected_name or not revision:
                raise ValueError("Malformed external-source pipeline fingerprint.")
            revisions.append(revision)
        return cls(*revisions)


@dataclass(frozen=True, slots=True)
class ExternalSourcePipelineMigration:
    """Typed rebuild scope derived from two persisted revision sets."""

    parser: bool
    resolution: bool
    model_projection: bool
    display: bool
    embeddings: bool

    @property
    def rendering(self) -> bool:
        """Compatibility view while callers move to the split projections."""

        return self.model_projection or self.display

    @property
    def requires_source_enumeration(self) -> bool:
        return self.parser or self.resolution

    @property
    def display_only(self) -> bool:
        return self.display and not any(
            (
                self.parser,
                self.resolution,
                self.model_projection,
                self.embeddings,
            )
        )

    @property
    def embedding_only(self) -> bool:
        return self.embeddings and not any(
            (
                self.parser,
                self.resolution,
                self.model_projection,
                self.display,
            )
        )


@dataclass(frozen=True, slots=True)
class PreparedExternalSourceDocument:
    document: ParsedExternalSourceDocument
    chunks: tuple[ExternalSourceSearchChunk, ...]
    embeddings: tuple[tuple[float, ...], ...]
    content_hash: str
    index_fingerprint: str
    vectors_reused: int = 0
    vectors_computed: int = 0


@dataclass(frozen=True, slots=True)
class ExternalSourceDocumentPreparation:
    """One document's complete, content-addressed embedding preparation input."""

    document: ParsedExternalSourceDocument
    chunks: tuple[ExternalSourceSearchChunk, ...]
    index_fingerprint: str
    content_hash: str | None = None
    reusable_embeddings: tuple[tuple[float, ...] | None, ...] | None = None
    retained_stored_vector_count: int = 0


@dataclass(frozen=True, slots=True)
class ExternalSourceEmbeddingDiagnostics:
    """Content-free facts about shared embedding inference calls."""

    inference_call_count: int = 0
    requested_vector_count: int = 0
    effective_batch_sizes: tuple[int, ...] = ()
    oversized_single_item_batches: int = 0


@dataclass(frozen=True, slots=True)
class ExternalSourcePreparationBatchResult:
    documents: tuple[PreparedExternalSourceDocument, ...]
    diagnostics: ExternalSourceEmbeddingDiagnostics


@dataclass(frozen=True, slots=True)
class ExternalSourcePreparationGroupBounds:
    max_documents: int
    max_input_chars: int
    max_missing_chunks: int
    max_vector_bytes: int


ExternalSourcePreparationLimit = Literal[
    "documents",
    "input_chars",
    "missing_chunks",
    "vector_bytes",
]


@dataclass(frozen=True, slots=True)
class ExternalSourcePreparationGroupResources:
    """Content-free estimate of resources retained while preparing one group."""

    documents: int
    input_chars: int
    missing_chunks: int
    estimated_vector_bytes: int

    def exceeded_categories(
        self, bounds: ExternalSourcePreparationGroupBounds
    ) -> tuple[ExternalSourcePreparationLimit, ...]:
        exceeded: list[ExternalSourcePreparationLimit] = []
        if self.documents > bounds.max_documents:
            exceeded.append("documents")
        if self.input_chars > bounds.max_input_chars:
            exceeded.append("input_chars")
        if self.missing_chunks > bounds.max_missing_chunks:
            exceeded.append("missing_chunks")
        if self.estimated_vector_bytes > bounds.max_vector_bytes:
            exceeded.append("vector_bytes")
        return tuple(exceeded)


@dataclass(frozen=True, slots=True)
class ExternalSourcePreparationGroupAdmission:
    """Decision for adding one whole document to a bounded preparation group."""

    resources: ExternalSourcePreparationGroupResources
    exceeded_categories: tuple[ExternalSourcePreparationLimit, ...]
    flush_before: bool
    isolated_over_target: bool

    @property
    def admitted(self) -> bool:
        """Whether the candidate belongs in the current (possibly empty) group."""

        return not self.flush_before


class ExternalSourcePublicationRaceError(RuntimeError):
    """Prepared input no longer matches the locked document generation."""


@dataclass(frozen=True, slots=True)
class ExternalSourceStoredInput:
    """Exact stored chunk generation observed before preparation."""

    chunk_key: str
    model_text: str
    embedding: tuple[float, ...] | None


@dataclass(frozen=True, slots=True)
class ExternalSourcePublicationExpectation:
    document_id: UUID | None
    content_hash: str | None = None
    index_fingerprint: str | None = None
    stored_inputs: tuple[ExternalSourceStoredInput, ...] = ()

    @property
    def stored_vector_count(self) -> int:
        return sum(item.embedding is not None for item in self.stored_inputs)


@dataclass(frozen=True, slots=True)
class ExternalSourceIndexState:
    """Lightweight persisted facts needed to decide whether indexing is current."""

    content_hash: str
    index_fingerprint: str
    has_chunks: bool
    embeddings_complete: bool


def external_source_pipeline_revisions(
    settings: Settings,
) -> ExternalSourcePipelineRevisions:
    """Return explicit revisions for each independently persisted stage."""

    return ExternalSourcePipelineRevisions(
        parser=_short_revision({"parser": EXTERNAL_SOURCE_PARSER_VERSION}),
        resolution=_short_revision({"resolution": EXTERNAL_SOURCE_RESOLUTION_VERSION}),
        model_projection=_short_revision(
            {
                "chunker": EXTERNAL_SOURCE_CHUNKER_VERSION,
                "model_renderer": EXTERNAL_SOURCE_MODEL_RENDERER_VERSION,
                "search_normalization": SEARCH_NORMALIZATION_PROFILE,
                "chunk_soft_min_chars": settings.external_source_chunk_soft_min_chars,
                "chunk_soft_max_chars": settings.external_source_chunk_soft_max_chars,
            }
        ),
        display=_short_revision(
            {"display_renderer": (EXTERNAL_SOURCE_DISPLAY_MARKDOWN_CONTRACT_VERSION)}
        ),
        embeddings=_short_revision(
            {
                "model": settings.embedding_model_name,
                "dimensions": settings.pgvector_dimensions,
                "backend": settings.embedding_backend,
            }
        ),
    )


def external_source_pipeline_migration(
    completed: str | None, settings: Settings
) -> ExternalSourcePipelineMigration:
    current = external_source_pipeline_revisions(settings)
    previous = ExternalSourcePipelineRevisions.parse(completed)
    if previous is None:
        return ExternalSourcePipelineMigration(
            parser=True,
            resolution=True,
            model_projection=True,
            display=True,
            embeddings=True,
        )
    return ExternalSourcePipelineMigration(
        parser=previous.parser != current.parser,
        resolution=previous.resolution != current.resolution,
        model_projection=previous.model_projection != current.model_projection,
        display=previous.display != current.display,
        embeddings=previous.embeddings != current.embeddings,
    )


def translate_retained_development_v2_fingerprint(
    value: str,
    settings: Settings,
) -> ExternalSourcePipelineRevisions:
    """Translate only the one reviewed, unreleased retained v2 fingerprint."""

    if value != RETAINED_DEVELOPMENT_PIPELINE_V2_FINGERPRINT:
        raise ValueError("Fingerprint is not the retained development v2 pipeline.")
    translated = external_source_pipeline_revisions(settings)
    expected_owned_stages = (
        "da9e1179f39e811b",
        "ec2b75b49fecb8e5",
        "b7880f216c962ab4",
        "e89cd20f341dfe33",
        "84eb4c79eaaa7135",
    )
    if (
        translated.parser,
        translated.resolution,
        translated.model_projection,
        translated.display,
        translated.embeddings,
    ) != expected_owned_stages:
        raise ValueError(
            "Current settings do not match the retained development v2 pipeline."
        )
    return translated


def external_source_index_fingerprint(settings: Settings) -> str:
    """Serialize the explicit pipeline revisions for legacy storage columns."""

    return external_source_pipeline_revisions(settings).serialize()


def _short_revision(payload: object) -> str:
    return sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def external_source_content_hash(
    raw_source: str,
    *,
    title: str | None = None,
    parser_inputs: object | None = None,
) -> str:
    """Hash every upstream input capable of changing the stored projection."""

    payload = {
        "raw_source": raw_source,
        "title": title,
        "parser_inputs": parser_inputs,
    }
    return sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


async def prepare_external_source_document(
    document: ParsedExternalSourceDocument,
    chunks: tuple[ExternalSourceSearchChunk, ...],
    *,
    embedding_runtime: EmbeddingRuntime,
    settings: Settings,
    index_fingerprint: str,
    content_hash: str | None = None,
    reusable_embeddings: tuple[tuple[float, ...] | None, ...] | None = None,
    between_batches: Callable[[], Awaitable[None]] | None = None,
) -> PreparedExternalSourceDocument:
    result = await prepare_external_source_documents(
        (
            ExternalSourceDocumentPreparation(
                document=document,
                chunks=chunks,
                content_hash=content_hash,
                index_fingerprint=index_fingerprint,
                reusable_embeddings=reusable_embeddings,
            ),
        ),
        embedding_runtime=embedding_runtime,
        settings=settings,
        between_batches=between_batches,
    )
    return result.documents[0]


async def prepare_external_source_documents(
    preparations: tuple[ExternalSourceDocumentPreparation, ...],
    *,
    embedding_runtime: EmbeddingRuntime,
    settings: Settings,
    between_batches: Callable[[], Awaitable[None]] | None = None,
) -> ExternalSourcePreparationBatchResult:
    """Embed missing inputs across documents and reassemble exact document order."""

    dimensions = settings.pgvector_dimensions
    document_vectors: list[list[tuple[float, ...] | None]] = []
    missing_counts: list[int] = []
    missing_coordinates: list[tuple[int, int]] = []
    for document_index, preparation in enumerate(preparations):
        reusable_embeddings = preparation.reusable_embeddings
        if reusable_embeddings is not None and len(reusable_embeddings) != len(
            preparation.chunks
        ):
            raise ValueError(
                "External-source embeddings have the wrong count or dimensions."
            )
        vectors: list[tuple[float, ...] | None] = [None] * len(preparation.chunks)
        if reusable_embeddings is not None:
            for chunk_index, vector in enumerate(reusable_embeddings):
                if vector is None:
                    continue
                if len(vector) != dimensions:
                    raise ValueError(
                        "External-source embeddings have the wrong count or dimensions."
                    )
                # Reusable vectors are immutable tuples captured by the publication
                # expectation. Keep that exact snapshot instead of copying every
                # float into a second retained vector.
                vectors[chunk_index] = vector
        document_vectors.append(vectors)
        document_missing = [
            (document_index, chunk_index)
            for chunk_index, vector in enumerate(vectors)
            if vector is None
        ]
        missing_counts.append(len(document_missing))
        missing_coordinates.extend(document_missing)

    # Normal inputs share full runtime calls even when oversized inputs occur between
    # them in document order. Oversized chunks are deterministic one-item calls and
    # cannot degrade unrelated normal work to batch_size=1.
    normal_coordinates = [
        coordinate
        for coordinate in missing_coordinates
        if not preparations[coordinate[0]].chunks[coordinate[1]].is_oversized
    ]
    oversized_coordinates = [
        coordinate
        for coordinate in missing_coordinates
        if preparations[coordinate[0]].chunks[coordinate[1]].is_oversized
    ]
    effective_batch_sizes: list[int] = []
    batch_size = settings.embedding_batch_size

    async def embed_coordinates(
        coordinates: list[tuple[int, int]], *, inference_batch_size: int
    ) -> None:
        if between_batches is not None:
            await between_batches()
        effective_batch_sizes.append(len(coordinates))
        computed = await asyncio.to_thread(
            embedding_runtime.embed_texts,
            [
                preparations[document_index].chunks[chunk_index].model_text
                for document_index, chunk_index in coordinates
            ],
            batch_size=inference_batch_size,
        )
        if len(computed) != len(coordinates) or any(
            len(vector) != dimensions for vector in computed
        ):
            raise ValueError(
                "External-source embeddings have the wrong count or dimensions."
            )
        for (document_index, chunk_index), vector in zip(
            coordinates, computed, strict=True
        ):
            document_vectors[document_index][chunk_index] = tuple(
                float(value) for value in vector
            )

    for offset in range(0, len(normal_coordinates), batch_size):
        await embed_coordinates(
            normal_coordinates[offset : offset + batch_size],
            inference_batch_size=batch_size,
        )
    for coordinate in oversized_coordinates:
        await embed_coordinates([coordinate], inference_batch_size=1)

    if any(vector is None for vectors in document_vectors for vector in vectors):
        raise RuntimeError("External-source embedding preparation remained incomplete.")
    prepared_documents = tuple(
        PreparedExternalSourceDocument(
            document=preparation.document,
            chunks=preparation.chunks,
            embeddings=tuple(
                vector
                for vector in document_vectors[document_index]
                if vector is not None
            ),
            content_hash=preparation.content_hash
            or external_source_content_hash(
                preparation.document.markdown,
                title=preparation.document.title,
            ),
            index_fingerprint=preparation.index_fingerprint,
            vectors_reused=len(preparation.chunks) - missing_counts[document_index],
            vectors_computed=missing_counts[document_index],
        )
        for document_index, preparation in enumerate(preparations)
    )
    return ExternalSourcePreparationBatchResult(
        documents=prepared_documents,
        diagnostics=ExternalSourceEmbeddingDiagnostics(
            inference_call_count=len(effective_batch_sizes),
            requested_vector_count=len(missing_coordinates),
            effective_batch_sizes=tuple(effective_batch_sizes),
            oversized_single_item_batches=len(oversized_coordinates),
        ),
    )


def external_source_preparation_group_resources(
    preparations: tuple[ExternalSourceDocumentPreparation, ...],
    *,
    vector_dimensions: int,
) -> ExternalSourcePreparationGroupResources:
    """Estimate every vector set retained while preparing a document group.

    The estimate includes the exact stored publication snapshot, the largest locked
    ORM graph loaded by one publication transaction, and one prepared output plus one
    transient runtime result for every missing vector. Reused prepared vectors share
    their immutable tuple with the stored snapshot. The transient term is conservative
    because inference returns only one runtime batch at a time, but keeps admission
    independent of runtime batch sizing.
    """

    if vector_dimensions <= 0:
        raise ValueError("External-source vector dimensions must be positive.")
    missing_chunks = 0
    input_chars = 0
    stored_vectors = 0
    largest_locked_document_vectors = 0
    for preparation in preparations:
        if preparation.retained_stored_vector_count < 0:
            raise ValueError(
                "External-source retained stored vector count cannot be negative."
            )
        reusable = preparation.reusable_embeddings
        if reusable is not None and len(reusable) != len(preparation.chunks):
            raise ValueError(
                "External-source embeddings have the wrong count or dimensions."
            )
        stored_vectors += preparation.retained_stored_vector_count
        largest_locked_document_vectors = max(
            largest_locked_document_vectors,
            preparation.retained_stored_vector_count,
        )
        for chunk_index, chunk in enumerate(preparation.chunks):
            if reusable is None or reusable[chunk_index] is None:
                missing_chunks += 1
                input_chars += len(chunk.model_text)
    # A Python float object and its tuple pointer consume roughly 32 bytes in the
    # retained representation, plus fixed tuple overhead for each vector.
    vector_bytes = vector_dimensions * 32 + 64
    return ExternalSourcePreparationGroupResources(
        documents=len(preparations),
        input_chars=input_chars,
        missing_chunks=missing_chunks,
        # Stored vectors are reused by immutable reference. Missing vectors retain
        # one prepared tuple plus one conservative transient runtime result. Short
        # publication transactions load at most one additional locked ORM graph.
        estimated_vector_bytes=(
            stored_vectors + largest_locked_document_vectors + (missing_chunks * 2)
        )
        * vector_bytes,
    )


def external_source_preparation_group_admission(
    current: tuple[ExternalSourceDocumentPreparation, ...],
    candidate: ExternalSourceDocumentPreparation,
    *,
    bounds: ExternalSourcePreparationGroupBounds,
    vector_dimensions: int,
) -> ExternalSourcePreparationGroupAdmission:
    """Apply the canonical whole-document group admission policy.

    Crossing any target flushes a non-empty fitting group. A candidate that exceeds
    a target by itself is admitted as an explicit best-effort singleton; callers must
    publish it before considering a neighboring document.
    """

    resources = external_source_preparation_group_resources(
        (*current, candidate), vector_dimensions=vector_dimensions
    )
    exceeded = resources.exceeded_categories(bounds)
    flush_before = bool(current and exceeded)
    return ExternalSourcePreparationGroupAdmission(
        resources=resources,
        exceeded_categories=exceeded,
        flush_before=flush_before,
        isolated_over_target=bool(not current and exceeded),
    )


def external_source_document_is_fresh(
    record: ExternalSourceDocument | None,
    *,
    content_hash: str,
    index_fingerprint: str,
    allow_empty: bool = False,
) -> bool:
    state = (
        ExternalSourceIndexState(
            content_hash=record.content_hash,
            index_fingerprint=record.index_fingerprint,
            has_chunks=bool(record.chunks),
            embeddings_complete=all(
                chunk.embedding is not None for chunk in record.chunks
            ),
        )
        if record is not None
        else None
    )
    return external_source_index_state_is_fresh(
        state,
        content_hash=content_hash,
        index_fingerprint=index_fingerprint,
        allow_empty=allow_empty,
    )


def external_source_index_state_is_fresh(
    state: ExternalSourceIndexState | None,
    *,
    content_hash: str,
    index_fingerprint: str,
    allow_empty: bool = False,
) -> bool:
    return bool(
        state is not None
        and state.content_hash == content_hash
        and state.index_fingerprint == index_fingerprint
        and (state.has_chunks or allow_empty)
        and state.embeddings_complete
    )


async def publish_prepared_external_source_document(
    session_factory: async_sessionmaker[AsyncSession],
    prepared: PreparedExternalSourceDocument,
    *,
    source: str,
    lease_token: UUID,
    preference_version: int,
    expected_existing: ExternalSourcePublicationExpectation,
    observed_stale_generation: int | None = None,
) -> ExternalSourcePublicationMetrics:
    """Fence and atomically replace one complete document in a short transaction."""

    async with session_factory() as session:
        async with session.begin():
            repository = ExternalSourceRepository(session)
            await repository.lock_projection_publication()
            await require_current_preference(session, source, preference_version)
            await ExternalSourceSyncStateService(session).require_lease(
                source, lease_token
            )
            current = await repository.load_document_for_publication(
                source, prepared.document.source_key
            )
            if expected_existing.document_id is None:
                if current is not None:
                    raise ExternalSourcePublicationRaceError(
                        "External-source document appeared during preparation."
                    )
            else:
                if (
                    current is None
                    or current.id != expected_existing.document_id
                    or current.content_hash != expected_existing.content_hash
                    or current.index_fingerprint != expected_existing.index_fingerprint
                ):
                    raise ExternalSourcePublicationRaceError(
                        "External-source generation changed during preparation."
                    )
                if not external_source_publication_expectation_matches(
                    current, expected_existing
                ):
                    raise ExternalSourcePublicationRaceError(
                        "External-source generation changed during preparation."
                    )
            result = await repository.reconcile_loaded_document(
                current,
                prepared.document,
                prepared.chunks,
                embeddings=prepared.embeddings,
                content_hash=prepared.content_hash,
                index_fingerprint=prepared.index_fingerprint,
            )
            if observed_stale_generation is not None:
                await repository.clear_projection_stale(
                    source,
                    prepared.document.source_key,
                    observed_stale_generation,
                )
            return result.metrics


def external_source_publication_expectation(
    record: ExternalSourceDocument | None,
) -> ExternalSourcePublicationExpectation:
    """Capture the exact stored generation that preparation is allowed to replace."""

    if record is None:
        return ExternalSourcePublicationExpectation(document_id=None)
    return ExternalSourcePublicationExpectation(
        document_id=record.id,
        content_hash=record.content_hash,
        index_fingerprint=record.index_fingerprint,
        stored_inputs=tuple(
            ExternalSourceStoredInput(
                chunk_key=chunk.chunk_key,
                model_text=chunk.model_text,
                embedding=_stored_chunk_vector(chunk),
            )
            for chunk in sorted(record.chunks, key=lambda item: item.chunk_key)
        ),
    )


def external_source_publication_expectation_matches(
    record: ExternalSourceDocument,
    expectation: ExternalSourcePublicationExpectation,
) -> bool:
    """Compare a locked graph to its snapshot without copying its vectors again."""

    if (
        record.id != expectation.document_id
        or record.content_hash != expectation.content_hash
        or record.index_fingerprint != expectation.index_fingerprint
    ):
        return False
    chunks = tuple(sorted(record.chunks, key=lambda item: item.chunk_key))
    if len(chunks) != len(expectation.stored_inputs):
        return False
    for chunk, expected in zip(chunks, expectation.stored_inputs, strict=True):
        if chunk.chunk_key != expected.chunk_key or chunk.model_text != expected.model_text:
            return False
        current_vector = getattr(chunk, "embedding", None)
        if expected.embedding is None:
            if current_vector is not None:
                return False
            continue
        if current_vector is None or len(current_vector) != len(expected.embedding):
            return False
        if any(
            float(current) != expected_value
            for current, expected_value in zip(
                current_vector, expected.embedding, strict=True
            )
        ):
            return False
    return True


def _stored_chunk_vector(chunk: object | None) -> tuple[float, ...] | None:
    embedding = getattr(chunk, "embedding", None)
    if embedding is None:
        return None
    return tuple(float(value) for value in cast(list[float], embedding))


async def publish_external_source_projection_metadata(
    session_factory: async_sessionmaker[AsyncSession],
    document: ParsedExternalSourceDocument,
    *,
    source: str,
    lease_token: UUID,
    preference_version: int,
    observed_stale_generation: int | None = None,
) -> ExternalSourcePublicationMetrics:
    """Fence and publish dependencies for an otherwise unchanged projection."""

    async with session_factory() as session:
        async with session.begin():
            repository = ExternalSourceRepository(session)
            await repository.lock_projection_publication()
            await require_current_preference(session, source, preference_version)
            await ExternalSourceSyncStateService(session).require_lease(
                source, lease_token
            )
            return await repository.refresh_projection_metadata(
                document,
                observed_stale_generation=observed_stale_generation,
            )


__all__ = [
    "EXTERNAL_SOURCE_CHUNKER_VERSION",
    "EXTERNAL_SOURCE_PARSER_VERSION",
    "EXTERNAL_SOURCE_RESOLUTION_VERSION",
    "EXTERNAL_SOURCE_MODEL_RENDERER_VERSION",
    "EXTERNAL_SOURCE_PIPELINE_ENVELOPE_VERSION",
    "RETAINED_DEVELOPMENT_PIPELINE_V2_FINGERPRINT",
    "ExternalSourceIndexState",
    "ExternalSourceDocumentPreparation",
    "ExternalSourceEmbeddingDiagnostics",
    "ExternalSourcePreparationBatchResult",
    "ExternalSourcePreparationGroupAdmission",
    "ExternalSourcePreparationGroupBounds",
    "ExternalSourcePreparationGroupResources",
    "ExternalSourcePreparationLimit",
    "ExternalSourcePublicationRaceError",
    "ExternalSourcePublicationExpectation",
    "ExternalSourceStoredInput",
    "ExternalSourcePipelineMigration",
    "ExternalSourcePipelineRevisions",
    "PreparedExternalSourceDocument",
    "external_source_document_is_fresh",
    "external_source_content_hash",
    "external_source_index_fingerprint",
    "external_source_index_state_is_fresh",
    "external_source_pipeline_migration",
    "external_source_pipeline_revisions",
    "external_source_preparation_group_admission",
    "external_source_preparation_group_resources",
    "external_source_publication_expectation",
    "external_source_publication_expectation_matches",
    "prepare_external_source_document",
    "prepare_external_source_documents",
    "publish_prepared_external_source_document",
    "publish_external_source_projection_metadata",
    "translate_retained_development_v2_fingerprint",
]
