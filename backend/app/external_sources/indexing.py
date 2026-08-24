"""Prepare external-source vectors outside transactions and publish atomically."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from hashlib import sha256
import json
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
from app.external_sources.repository import ExternalSourceRepository
from app.rag.embeddings import EmbeddingRuntime
from doc_processing.retrieval.search_normalization import SEARCH_NORMALIZATION_PROFILE


EXTERNAL_SOURCE_PARSER_VERSION = "external-source-parser-v1"
EXTERNAL_SOURCE_CHUNKER_VERSION = "external-source-chunker-v1"
EXTERNAL_SOURCE_MODEL_RENDERER_VERSION = "external-source-model-renderer-v1"


@dataclass(frozen=True, slots=True)
class PreparedExternalSourceDocument:
    document: ParsedExternalSourceDocument
    chunks: tuple[ExternalSourceSearchChunk, ...]
    embeddings: tuple[tuple[float, ...], ...]
    content_hash: str
    index_fingerprint: str


@dataclass(frozen=True, slots=True)
class ExternalSourceIndexState:
    """Lightweight persisted facts needed to decide whether indexing is current."""

    content_hash: str
    index_fingerprint: str
    has_chunks: bool
    embeddings_complete: bool


def external_source_index_fingerprint(settings: Settings) -> str:
    """Hash every output-affecting parser, chunker, and embedding setting."""

    payload = {
        "model": settings.embedding_model_name,
        "dimensions": settings.pgvector_dimensions,
        "backend": settings.embedding_backend,
        "parser": EXTERNAL_SOURCE_PARSER_VERSION,
        "chunker": EXTERNAL_SOURCE_CHUNKER_VERSION,
        "model_renderer": EXTERNAL_SOURCE_MODEL_RENDERER_VERSION,
        "search_normalization": SEARCH_NORMALIZATION_PROFILE,
        "chunk_soft_min_chars": settings.external_source_chunk_soft_min_chars,
        "chunk_soft_max_chars": settings.external_source_chunk_soft_max_chars,
    }
    return sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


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
    between_batches: Callable[[], Awaitable[None]] | None = None,
) -> PreparedExternalSourceDocument:
    vectors: list[list[float]] = []
    batch_size = settings.embedding_batch_size
    for offset in range(0, len(chunks), batch_size):
        if between_batches is not None:
            await between_batches()
        batch = chunks[offset : offset + batch_size]
        inference_batch_size = (
            1 if any(chunk.is_oversized for chunk in batch) else batch_size
        )
        vectors.extend(
            await asyncio.to_thread(
                embedding_runtime.embed_texts,
                [chunk.model_text for chunk in batch],
                batch_size=inference_batch_size,
            )
        )
    dimensions = settings.pgvector_dimensions
    if len(vectors) != len(chunks) or any(
        len(vector) != dimensions for vector in vectors
    ):
        raise ValueError(
            "External-source embeddings have the wrong count or dimensions."
        )
    return PreparedExternalSourceDocument(
        document=document,
        chunks=chunks,
        embeddings=tuple(tuple(float(value) for value in vector) for vector in vectors),
        content_hash=content_hash
        or external_source_content_hash(
            document.markdown,
            title=document.title,
        ),
        index_fingerprint=index_fingerprint,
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
    observed_stale_generation: int | None = None,
) -> None:
    """Fence and atomically replace one complete document in a short transaction."""

    async with session_factory() as session:
        async with session.begin():
            repository = ExternalSourceRepository(session)
            await repository.lock_projection_publication()
            await require_current_preference(session, source, preference_version)
            await ExternalSourceSyncStateService(session).require_lease(
                source, lease_token
            )
            await repository.replace_document(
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


async def publish_external_source_projection_metadata(
    session_factory: async_sessionmaker[AsyncSession],
    document: ParsedExternalSourceDocument,
    *,
    source: str,
    lease_token: UUID,
    preference_version: int,
    observed_stale_generation: int | None = None,
) -> None:
    """Fence and publish dependencies for an otherwise unchanged projection."""

    async with session_factory() as session:
        async with session.begin():
            repository = ExternalSourceRepository(session)
            await repository.lock_projection_publication()
            await require_current_preference(session, source, preference_version)
            await ExternalSourceSyncStateService(session).require_lease(
                source, lease_token
            )
            await repository.refresh_projection_metadata(
                document,
                observed_stale_generation=observed_stale_generation,
            )


__all__ = [
    "EXTERNAL_SOURCE_CHUNKER_VERSION",
    "EXTERNAL_SOURCE_PARSER_VERSION",
    "EXTERNAL_SOURCE_MODEL_RENDERER_VERSION",
    "ExternalSourceIndexState",
    "PreparedExternalSourceDocument",
    "external_source_document_is_fresh",
    "external_source_content_hash",
    "external_source_index_fingerprint",
    "external_source_index_state_is_fresh",
    "prepare_external_source_document",
    "publish_prepared_external_source_document",
    "publish_external_source_projection_metadata",
]
