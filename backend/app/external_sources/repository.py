"""Persistence boundary for mutable external-source corpora."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from datetime import UTC, datetime
from sqlalchemy import case, delete, select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.upsert import postgres_upsert_insert
from app.external_sources.models import (
    ExternalSourceCatalogIdentity,
    ExternalSourceSyncState,
    ExternalSourceDocument,
    ExternalSourceNlabAlias,
    ExternalSourceReferenceEdge,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
    ExternalSource,
    ExternalSourceProjectionGeneration,
    ExternalSourceProjectionStale,
    ExternalSourceResolutionDependency,
)
from app.external_sources.catalog import (
    legacy_reference_identity_projection,
    reference_identity_projection,
)
from doc_processing.retrieval.search_normalization import normalize_search_query


_IDENTITY_INVALIDATION_BATCH_SIZE = 1_000


@dataclass(frozen=True, slots=True)
class ExternalSourceRowDelta:
    """Content-free row effects from one document publication."""

    inserted: int = 0
    updated: int = 0
    deleted: int = 0
    retained: int = 0


@dataclass(frozen=True, slots=True)
class ExternalSourcePublicationMetrics:
    """Test-visible differential publication effects, never source content."""

    documents: ExternalSourceRowDelta = ExternalSourceRowDelta()
    sections: ExternalSourceRowDelta = ExternalSourceRowDelta()
    chunks: ExternalSourceRowDelta = ExternalSourceRowDelta()
    vectors: ExternalSourceRowDelta = ExternalSourceRowDelta()
    catalog_identities: ExternalSourceRowDelta = ExternalSourceRowDelta()
    aliases: ExternalSourceRowDelta = ExternalSourceRowDelta()
    reference_edges: ExternalSourceRowDelta = ExternalSourceRowDelta()
    resolution_dependencies: ExternalSourceRowDelta = ExternalSourceRowDelta()


@dataclass(frozen=True, slots=True)
class ExternalSourcePublicationResult:
    document: ExternalSourceDocument
    metrics: ExternalSourcePublicationMetrics


if TYPE_CHECKING:
    from app.external_sources.contracts import (
        ExternalSourceCatalogIdentity as CatalogIdentityDraft,
        ExternalSourceCatalogLookup,
        ParsedExternalSourceDocument,
        ExternalSourceSearchChunk as ChunkDraft,
    )


class ExternalSourceRepository:
    """Read and replace external-source documents in a caller-owned transaction."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def lock_projection_publication(self) -> None:
        """Acquire the global publication mutex before any source-state row lock."""

        await self._lock_projection_publication()

    async def current_commit(self, source: ExternalSource | str) -> str | None:
        state = await self.session.get(ExternalSourceSyncState, str(source))
        return state.upstream_commit if state is not None else None

    async def projection_stale_documents(
        self, source: ExternalSource | str
    ) -> tuple[tuple[str, int], ...]:
        rows = await self.session.execute(
            select(
                ExternalSourceProjectionStale.owner_source_key,
                ExternalSourceProjectionStale.generation,
            )
            .where(
                ExternalSourceProjectionStale.owner_source
                == ExternalSource(source).value
            )
            .order_by(ExternalSourceProjectionStale.owner_source_key)
        )
        return tuple((source_key, generation) for source_key, generation in rows)

    async def clear_projection_stale(
        self, source: ExternalSource | str, source_key: str, generation: int
    ) -> bool:
        result = await self.session.execute(
            delete(ExternalSourceProjectionStale).where(
                ExternalSourceProjectionStale.owner_source
                == ExternalSource(source).value,
                ExternalSourceProjectionStale.owner_source_key == source_key,
                ExternalSourceProjectionStale.generation == generation,
            )
        )
        return bool(getattr(result, "rowcount", 0))

    async def has_exact_projection_stale_generation(
        self, source: ExternalSource | str, source_key: str, generation: int
    ) -> bool:
        """Lock and admit only the durable stale generation that was prepared."""

        current = await self.session.scalar(
            select(ExternalSourceProjectionStale.generation)
            .where(
                ExternalSourceProjectionStale.owner_source
                == ExternalSource(source).value,
                ExternalSourceProjectionStale.owner_source_key == source_key,
            )
            .with_for_update()
        )
        return current == generation

    async def replace_document(
        self,
        document: "ParsedExternalSourceDocument",
        chunks: "tuple[ChunkDraft, ...]",
        *,
        embeddings: "tuple[tuple[float, ...], ...] | None" = None,
        content_hash: str | None = None,
        index_fingerprint: str = "pending-backfill",
    ) -> ExternalSourceDocument:
        """Compatibility wrapper for differential document publication."""

        result = await self.reconcile_document(
            document,
            chunks,
            embeddings=embeddings,
            content_hash=content_hash,
            index_fingerprint=index_fingerprint,
        )
        return result.document

    async def reconcile_document(
        self,
        document: "ParsedExternalSourceDocument",
        chunks: "tuple[ChunkDraft, ...]",
        *,
        embeddings: "tuple[tuple[float, ...], ...] | None" = None,
        content_hash: str | None = None,
        index_fingerprint: str = "pending-backfill",
    ) -> ExternalSourcePublicationResult:
        """Reconcile one complete document by deterministic logical child keys."""

        source = ExternalSource(document.source).value
        _validate_chunks(document.markdown, chunks, embeddings)
        await self.lock_projection_publication()
        existing = await self.load_document_for_publication(source, document.source_key)
        return await self.reconcile_loaded_document(
            existing,
            document,
            chunks,
            embeddings=embeddings,
            content_hash=content_hash,
            index_fingerprint=index_fingerprint,
        )

    async def load_document_for_publication(
        self, source: ExternalSource | str, source_key: str
    ) -> ExternalSourceDocument | None:
        """Load and row-lock the complete graph required by one publication."""

        return await self.session.scalar(
            select(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source == ExternalSource(source).value,
                ExternalSourceDocument.source_key == source_key,
            )
            .options(
                selectinload(ExternalSourceDocument.catalog_identities),
                selectinload(ExternalSourceDocument.sections),
                selectinload(ExternalSourceDocument.chunks),
                selectinload(ExternalSourceDocument.nlab_aliases),
                selectinload(ExternalSourceDocument.reference_edges),
                selectinload(ExternalSourceDocument.resolution_dependencies),
            )
            .with_for_update()
        )

    async def reconcile_loaded_document(
        self,
        existing: ExternalSourceDocument | None,
        document: "ParsedExternalSourceDocument",
        chunks: "tuple[ChunkDraft, ...]",
        *,
        embeddings: "tuple[tuple[float, ...], ...] | None" = None,
        content_hash: str | None = None,
        index_fingerprint: str = "pending-backfill",
    ) -> ExternalSourcePublicationResult:
        """Reconcile a graph already loaded under the publication mutex."""

        source = ExternalSource(document.source).value
        _validate_chunks(document.markdown, chunks, embeddings)
        if existing is not None and (
            existing.source != source or existing.source_key != document.source_key
        ):
            raise ValueError(
                "Loaded external-source document does not match the publication."
            )
        old_identities = _existing_identity_projection(existing)
        identity_projection = reference_identity_projection(document)
        await self._invalidate_changed_identities(
            old_identities,
            identity_projection,
            replacing_source=source,
            replacing_source_key=document.source_key,
        )
        incoming_document = {
            "title": document.title,
            "normalized_title": normalize_external_source_identity(document.title),
            "canonical_url": document.canonical_url,
            "markdown": document.markdown,
            "content_hash": content_hash
            or sha256(document.markdown.encode("utf-8")).hexdigest(),
            "index_fingerprint": index_fingerprint,
        }
        if existing is None:
            record = ExternalSourceDocument(
                source=source,
                source_key=document.source_key,
                **incoming_document,
            )
            self.session.add(record)
            document_delta = ExternalSourceRowDelta(inserted=1)
        else:
            record = existing
            changed = _update_changed_fields(record, incoming_document)
            document_delta = ExternalSourceRowDelta(
                updated=int(changed), retained=int(not changed)
            )

        section_delta = _reconcile_sections(record, document)
        chunk_delta, vector_delta = _reconcile_chunks(
            record, chunks, embeddings=embeddings
        )
        edge_delta = _reconcile_reference_edges(record, document)
        alias_delta = _reconcile_aliases(record, document)
        identity_delta = _reconcile_catalog_identities(record, identity_projection)
        dependency_delta = _reconcile_resolution_dependencies(record, document)
        await self.session.flush()
        return ExternalSourcePublicationResult(
            document=record,
            metrics=ExternalSourcePublicationMetrics(
                documents=document_delta,
                sections=section_delta,
                chunks=chunk_delta,
                vectors=vector_delta,
                catalog_identities=identity_delta,
                aliases=alias_delta,
                reference_edges=edge_delta,
                resolution_dependencies=dependency_delta,
            ),
        )

    async def replace_document_chunks(
        self,
        record: ExternalSourceDocument,
        chunks: "tuple[ChunkDraft, ...]",
        *,
        embeddings: "tuple[tuple[float, ...], ...]",
        index_fingerprint: str,
    ) -> ExternalSourcePublicationMetrics:
        """Replace only one stored document's derived chunk projection.

        Stored-snapshot migrations deliberately leave the canonical document and
        all parser/resolution-owned rows untouched. Existing chunk rows retain
        their database identity when their stable chunk key survives.
        """

        _validate_chunks(record.markdown, chunks, embeddings)
        chunk_delta, vector_delta = _reconcile_chunks(
            record, chunks, embeddings=embeddings
        )
        document_changed = _update_changed_fields(
            record, {"index_fingerprint": index_fingerprint}
        )
        await self.session.flush()
        return ExternalSourcePublicationMetrics(
            documents=ExternalSourceRowDelta(
                updated=int(document_changed), retained=int(not document_changed)
            ),
            chunks=chunk_delta,
            vectors=vector_delta,
        )

    async def replace_document_resolution_projection(
        self,
        record: ExternalSourceDocument,
        document: "ParsedExternalSourceDocument",
        chunks: "tuple[ChunkDraft, ...]",
        *,
        embeddings: "tuple[tuple[float, ...], ...]",
        index_fingerprint: str,
    ) -> ExternalSourcePublicationMetrics:
        """Replace only facts derived from resolving a stored canonical snapshot."""

        if (record.source, record.source_key) != (
            document.source,
            document.source_key,
        ):
            raise ValueError("Stored dependency repair targeted the wrong document.")
        chunk_metrics = await self.replace_document_chunks(
            record,
            chunks,
            embeddings=embeddings,
            index_fingerprint=index_fingerprint,
        )
        edge_delta = _reconcile_reference_edges(record, document)
        dependency_delta = _reconcile_resolution_dependencies(record, document)
        await self.session.flush()
        return ExternalSourcePublicationMetrics(
            documents=chunk_metrics.documents,
            chunks=chunk_metrics.chunks,
            vectors=chunk_metrics.vectors,
            reference_edges=edge_delta,
            resolution_dependencies=dependency_delta,
        )

    async def delete_document(
        self, source: ExternalSource | str, source_key: str
    ) -> bool:
        await self.lock_projection_publication()
        existing = await self.session.scalar(
            select(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source == ExternalSource(source).value,
                ExternalSourceDocument.source_key == source_key,
            )
            .options(
                selectinload(ExternalSourceDocument.catalog_identities),
                selectinload(ExternalSourceDocument.sections),
                selectinload(ExternalSourceDocument.nlab_aliases),
            )
        )
        if existing is None:
            return False
        await self._invalidate_changed_identities(
            _existing_identity_projection(existing),
            (),
            replacing_source=ExternalSource(source).value,
            replacing_source_key=source_key,
        )
        await self.session.delete(existing)
        await self.session.execute(
            delete(ExternalSourceProjectionStale).where(
                ExternalSourceProjectionStale.owner_source
                == ExternalSource(source).value,
                ExternalSourceProjectionStale.owner_source_key == source_key,
            )
        )
        await self.session.flush()
        return True

    async def refresh_projection_metadata(
        self,
        document: "ParsedExternalSourceDocument",
        *,
        observed_stale_generation: int | None = None,
    ) -> ExternalSourcePublicationMetrics:
        """Refresh compact invalidation state without rebuilding unchanged output."""

        await self.lock_projection_publication()
        record = await self.session.scalar(
            select(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source == document.source,
                ExternalSourceDocument.source_key == document.source_key,
            )
            .options(
                selectinload(ExternalSourceDocument.catalog_identities),
                selectinload(ExternalSourceDocument.resolution_dependencies),
                selectinload(ExternalSourceDocument.sections),
                selectinload(ExternalSourceDocument.nlab_aliases),
            )
        )
        if record is None:
            raise LookupError(
                "Cannot refresh metadata for a missing external document."
            )
        projection = reference_identity_projection(document)
        await self._invalidate_changed_identities(
            _existing_identity_projection(record),
            projection,
            replacing_source=document.source,
            replacing_source_key=document.source_key,
        )
        identity_delta = _reconcile_catalog_identities(record, projection)
        dependency_delta = _reconcile_resolution_dependencies(record, document)
        if observed_stale_generation is not None:
            await self.clear_projection_stale(
                document.source,
                document.source_key,
                observed_stale_generation,
            )
        await self.session.flush()
        return ExternalSourcePublicationMetrics(
            documents=ExternalSourceRowDelta(retained=1),
            catalog_identities=identity_delta,
            resolution_dependencies=dependency_delta,
        )

    async def _invalidate_changed_identities(
        self,
        old_identities: tuple["CatalogIdentityDraft", ...],
        new_identities: tuple["CatalogIdentityDraft", ...],
        *,
        replacing_source: str,
        replacing_source_key: str,
    ) -> None:
        old_by_key = _draft_identity_targets(old_identities)
        new_by_key = _draft_identity_targets(new_identities)
        candidate_changed = tuple(
            key
            for key in sorted(set(old_by_key) | set(new_by_key))
            if old_by_key.get(key, set()) != new_by_key.get(key, set())
        )
        if not candidate_changed:
            return
        affected: set[tuple[str, str]] = set()
        lookup_key = tuple_(
            ExternalSourceResolutionDependency.target_source,
            ExternalSourceResolutionDependency.lookup_kind,
            ExternalSourceResolutionDependency.scope_source_key,
            ExternalSourceResolutionDependency.lookup_hash,
            ExternalSourceResolutionDependency.lookup_identity,
        )
        for offset in range(
            0, len(candidate_changed), _IDENTITY_INVALIDATION_BATCH_SIZE
        ):
            batch = candidate_changed[
                offset : offset + _IDENTITY_INVALIDATION_BATCH_SIZE
            ]
            rows = await self.session.execute(
                select(
                    ExternalSourceDocument.source,
                    ExternalSourceDocument.source_key,
                )
                .join(ExternalSourceResolutionDependency)
                .where(lookup_key.in_(batch))
                .with_for_update(of=ExternalSourceDocument)
            )
            affected.update(
                (owner_source, owner_key) for owner_source, owner_key in rows
            )
        affected.discard((replacing_source, replacing_source_key))
        if not affected:
            return
        generation = await self._next_projection_generation()
        now = datetime.now(UTC)
        for owner_source, owner_source_key in affected:
            await self._upsert_projection_stale(
                owner_source,
                owner_source_key,
                generation,
            )
            # First-use invalidation can race the scheduler's admission. Keep
            # its ownership/checkpoint fields intact and atomically make repair due.
            statement = postgres_upsert_insert(ExternalSourceSyncState).values(
                source=owner_source,
                reconciliation_incomplete=False,
                next_run_at=now,
            )
            await self.session.execute(
                statement.on_conflict_do_update(
                    index_elements=["source"],
                    set_={
                        "next_run_at": case(
                            (
                                ExternalSourceSyncState.last_error_code.not_in(
                                    ["interrupted", "preference_changed"]
                                )
                                & (ExternalSourceSyncState.next_run_at > now),
                                ExternalSourceSyncState.next_run_at,
                            ),
                            else_=now,
                        )
                    },
                )
            )

    async def _upsert_projection_stale(
        self,
        owner_source: str,
        owner_source_key: str,
        generation: int,
    ) -> None:
        """Atomically retain the newest invalidation for one logical work key."""

        statement = postgres_upsert_insert(ExternalSourceProjectionStale).values(
            owner_source=owner_source,
            owner_source_key=owner_source_key,
            generation=generation,
        )
        excluded_generation = statement.excluded.generation
        await self.session.execute(
            statement.on_conflict_do_update(
                index_elements=[
                    ExternalSourceProjectionStale.__table__.c.owner_source,
                    ExternalSourceProjectionStale.__table__.c.owner_source_key,
                ],
                set_={
                    "generation": case(
                        (
                            ExternalSourceProjectionStale.generation
                            < excluded_generation,
                            excluded_generation,
                        ),
                        else_=ExternalSourceProjectionStale.generation,
                    )
                },
            )
        )

    async def _next_projection_generation(self) -> int:
        state = await self._lock_projection_publication()
        state.generation += 1
        await self.session.flush()
        return state.generation

    async def _lock_projection_publication(
        self,
    ) -> ExternalSourceProjectionGeneration:
        """Serialize the short durable publication portion of projection writes."""

        state = await self.session.scalar(
            select(ExternalSourceProjectionGeneration)
            .where(ExternalSourceProjectionGeneration.id == 1)
            .with_for_update()
        )
        if state is None:
            raise RuntimeError(
                "Canonical external projection generation row id=1 is missing; "
                "database baseline initialization is incomplete."
            )
        return state

    async def get_document(
        self,
        source: ExternalSource | str,
        source_key: str,
        *,
        with_sections: bool = True,
    ) -> ExternalSourceDocument | None:
        statement = select(ExternalSourceDocument).where(
            ExternalSourceDocument.source == ExternalSource(source).value,
            ExternalSourceDocument.source_key == source_key,
        )
        if with_sections:
            statement = statement.options(
                selectinload(ExternalSourceDocument.sections),
                selectinload(ExternalSourceDocument.chunks),
            )
        return await self.session.scalar(statement)

    async def get_section(
        self,
        source: ExternalSource | str,
        source_key: str,
        section_key: str,
    ) -> ExternalSourceSection | None:
        return await self.session.scalar(
            select(ExternalSourceSection)
            .join(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source == ExternalSource(source).value,
                ExternalSourceDocument.source_key == source_key,
                ExternalSourceSection.section_key == section_key,
            )
            .options(selectinload(ExternalSourceSection.document))
        )

    async def get_tagged_section(self, tag: str) -> ExternalSourceSection | None:
        return await self.session.scalar(
            select(ExternalSourceSection)
            .join(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source == ExternalSource.STACKS.value,
                ExternalSourceSection.tag == tag.strip().upper(),
            )
            .order_by(ExternalSourceSection.ordinal, ExternalSourceSection.section_key)
        )

    async def get_tagged_document_section(
        self, tag: str
    ) -> (
        tuple[
            ExternalSourceDocument,
            ExternalSourceSection,
            tuple[ExternalSourceSection, ...],
        ]
        | None
    ):
        """Resolve a Stacks public tag and its explicitly linked proof sections."""

        row = (
            await self.session.execute(
                select(ExternalSourceDocument, ExternalSourceSection)
                .join(ExternalSourceSection)
                .where(
                    ExternalSourceDocument.source == ExternalSource.STACKS.value,
                    ExternalSourceSection.tag == tag.strip().upper(),
                )
                .order_by(
                    ExternalSourceDocument.source_key, ExternalSourceSection.ordinal
                )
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
                    select(ExternalSourceSection)
                    .where(
                        ExternalSourceSection.document_id == document.id,
                        ExternalSourceSection.section_key.in_(
                            section.linked_section_keys
                        ),
                    )
                    .order_by(ExternalSourceSection.ordinal)
                )
            )
        return document, section, linked

    async def document_references(
        self,
        source: ExternalSource | str,
        source_key: str,
    ) -> tuple[dict[str, str], ...]:
        rows = (
            await self.session.execute(
                select(
                    ExternalSourceReferenceEdge.target_source,
                    ExternalSourceReferenceEdge.target_source_key,
                    ExternalSourceReferenceEdge.target_section_key,
                )
                .join(ExternalSourceDocument)
                .where(
                    ExternalSourceDocument.source == ExternalSource(source).value,
                    ExternalSourceDocument.source_key == source_key,
                )
                .order_by(
                    ExternalSourceReferenceEdge.target_source,
                    ExternalSourceReferenceEdge.target_source_key,
                    ExternalSourceReferenceEdge.target_section_key,
                )
            )
        ).all()
        return tuple(
            {
                "source": target_source,
                "article": target_source_key,
                **(
                    {"section_key": target_section_key}
                    if target_section_key is not None
                    else {}
                ),
            }
            for target_source, target_source_key, target_section_key in rows
        )


def _validate_chunks(
    markdown: str,
    chunks: "tuple[ChunkDraft, ...]",
    embeddings: "tuple[tuple[float, ...], ...] | None",
) -> None:
    if embeddings is not None and len(embeddings) != len(chunks):
        raise ValueError("External-source embedding count must match chunks.")
    _require_unique_keys(tuple(chunk.chunk_key for chunk in chunks), "chunk")
    for chunk in chunks:
        if not (0 <= chunk.start_offset < chunk.end_offset <= len(markdown)):
            raise ValueError(
                f"External-source chunk {chunk.chunk_key!r} exceeds its parent "
                "Markdown."
            )
        if markdown[chunk.start_offset : chunk.end_offset] != chunk.canonical_text:
            raise ValueError(
                f"External-source chunk {chunk.chunk_key!r} canonical text does "
                "not match its parent Markdown slice."
            )


def _require_unique_keys(keys: tuple[Any, ...], name: str) -> None:
    if len(set(keys)) != len(keys):
        raise ValueError(f"Incoming external-source {name} keys are not unique.")


def _update_changed_fields(record: Any, values: dict[str, Any]) -> bool:
    changed = False
    for name, value in values.items():
        if getattr(record, name) == value:
            continue
        setattr(record, name, value)
        changed = True
    return changed


def _reconcile_sections(
    record: ExternalSourceDocument,
    document: "ParsedExternalSourceDocument",
) -> ExternalSourceRowDelta:
    existing_by_key = {section.section_key: section for section in record.sections}
    if len(existing_by_key) != len(record.sections):
        raise RuntimeError("Stored external-source section keys are not unique.")
    _require_unique_keys(tuple(section.key for section in document.sections), "section")
    inserted = updated = retained = 0
    projected: list[ExternalSourceSection] = []
    for section in document.sections:
        stored = existing_by_key.pop(section.key, None)
        values = {
            "kind": section.kind,
            "title": section.title,
            "heading_path": list(section.heading_path),
            "parent_key": section.parent_key,
            "ordinal": section.ordinal,
            "start_offset": section.start_offset,
            "end_offset": section.end_offset,
            "tag": section.tag.upper() if section.tag else None,
            "label": section.label,
            "linked_section_keys": list(section.linked_section_keys),
        }
        if stored is None:
            stored = ExternalSourceSection(section_key=section.key, **values)
            inserted += 1
        elif _update_changed_fields(stored, values):
            updated += 1
        else:
            retained += 1
        projected.append(stored)
    deleted = len(existing_by_key)
    record.sections[:] = projected
    return ExternalSourceRowDelta(inserted, updated, deleted, retained)


def _stored_vector(chunk: ExternalSourceSearchChunk) -> tuple[float, ...] | None:
    if chunk.embedding is None:
        return None
    return tuple(float(value) for value in chunk.embedding)  # type: ignore[union-attr]


def _reconcile_chunks(
    record: ExternalSourceDocument,
    chunks: "tuple[ChunkDraft, ...]",
    *,
    embeddings: "tuple[tuple[float, ...], ...] | None",
) -> tuple[ExternalSourceRowDelta, ExternalSourceRowDelta]:
    existing_by_key = {chunk.chunk_key: chunk for chunk in record.chunks}
    if len(existing_by_key) != len(record.chunks):
        raise RuntimeError("Stored external-source chunk keys are not unique.")
    _require_unique_keys(tuple(chunk.chunk_key for chunk in chunks), "chunk")
    inserted = updated = retained = 0
    vector_inserted = vector_updated = vector_retained = 0
    projected: list[ExternalSourceSearchChunk] = []
    for index, chunk in enumerate(chunks):
        incoming_vector = (
            None
            if embeddings is None
            else tuple(float(value) for value in embeddings[index])
        )
        stored = existing_by_key.pop(chunk.chunk_key, None)
        values = {
            "represented_section_keys": list(chunk.represented_section_keys),
            "kind": chunk.kind,
            "heading_path": list(chunk.heading_path),
            "model_text": chunk.model_text,
            "display_markdown": chunk.display_markdown,
            "search_text": chunk.search_text,
            "start_offset": chunk.start_offset,
            "end_offset": chunk.end_offset,
        }
        if stored is None:
            stored = ExternalSourceSearchChunk(
                chunk_key=chunk.chunk_key,
                embedding=(None if incoming_vector is None else list(incoming_vector)),
                **values,
            )
            inserted += 1
            vector_inserted += int(incoming_vector is not None)
        else:
            changed = _update_changed_fields(stored, values)
            if _stored_vector(stored) != incoming_vector:
                stored.embedding = (
                    None if incoming_vector is None else list(incoming_vector)
                )
                vector_updated += 1
                changed = True
            else:
                vector_retained += 1
            if changed:
                updated += 1
            else:
                retained += 1
        projected.append(stored)
    deleted_rows = tuple(existing_by_key.values())
    vector_deleted = sum(_stored_vector(chunk) is not None for chunk in deleted_rows)
    record.chunks[:] = projected
    return (
        ExternalSourceRowDelta(inserted, updated, len(deleted_rows), retained),
        ExternalSourceRowDelta(
            vector_inserted,
            vector_updated,
            vector_deleted,
            vector_retained,
        ),
    )


def _reference_edge_projection(
    document: "ParsedExternalSourceDocument",
) -> tuple[tuple[str, str, str | None], ...]:
    return tuple(
        dict.fromkeys(
            (
                occurrence.target.source,
                occurrence.target.article,
                occurrence.target.section_key,
            )
            for occurrence in document.link_occurrences
            if occurrence.target is not None
            and occurrence.relation in {"reference", "include"}
        )
    )


def _reconcile_reference_edges(
    record: ExternalSourceDocument,
    document: "ParsedExternalSourceDocument",
) -> ExternalSourceRowDelta:
    existing = {
        (edge.target_source, edge.target_source_key, edge.target_section_key): edge
        for edge in record.reference_edges
    }
    if len(existing) != len(record.reference_edges):
        raise RuntimeError("Stored external-source reference edge keys are not unique.")
    projected: list[ExternalSourceReferenceEdge] = []
    inserted = retained = 0
    for key in _reference_edge_projection(document):
        edge = existing.pop(key, None)
        if edge is None:
            edge = ExternalSourceReferenceEdge(
                target_source=key[0],
                target_source_key=key[1],
                target_section_key=key[2],
            )
            inserted += 1
        else:
            retained += 1
        projected.append(edge)
    deleted = len(existing)
    record.reference_edges[:] = projected
    return ExternalSourceRowDelta(inserted=inserted, deleted=deleted, retained=retained)


def _reconcile_aliases(
    record: ExternalSourceDocument,
    document: "ParsedExternalSourceDocument",
) -> ExternalSourceRowDelta:
    incoming = (
        tuple(
            dict.fromkeys(
                occurrence.raw_target.strip()
                for occurrence in document.link_occurrences
                if occurrence.relation == "redirect_alias"
                and occurrence.raw_target.strip()
            )
        )
        if record.source == ExternalSource.NLAB.value
        else ()
    )
    existing = {alias.alias: alias for alias in record.nlab_aliases}
    if len(existing) != len(record.nlab_aliases):
        raise RuntimeError("Stored external-source alias keys are not unique.")
    projected: list[ExternalSourceNlabAlias] = []
    inserted = retained = 0
    for key in incoming:
        alias = existing.pop(key, None)
        if alias is None:
            alias = ExternalSourceNlabAlias(alias=key)
            inserted += 1
        else:
            retained += 1
        projected.append(alias)
    deleted = len(existing)
    record.nlab_aliases[:] = projected
    return ExternalSourceRowDelta(inserted=inserted, deleted=deleted, retained=retained)


def _catalog_identity_key(identity: Any) -> tuple[str, ...]:
    if isinstance(identity, ExternalSourceCatalogIdentity):
        return (
            identity.target_source,
            identity.lookup_kind,
            identity.scope_source_key,
            identity.lookup_hash,
            identity.lookup_identity,
            identity.target_source_key,
            identity.target_section_key,
        )
    lookup = identity.lookup
    return (
        lookup.target_source,
        lookup.lookup_kind,
        lookup.scope_source_key or "",
        _lookup_hash(lookup.lookup_identity),
        lookup.lookup_identity,
        identity.target_source_key,
        identity.target_section_key or "",
    )


def _reconcile_catalog_identities(
    record: ExternalSourceDocument,
    projection: tuple["CatalogIdentityDraft", ...],
) -> ExternalSourceRowDelta:
    existing = {
        _catalog_identity_key(identity): identity
        for identity in record.catalog_identities
    }
    if len(existing) != len(record.catalog_identities):
        raise RuntimeError("Stored external-source identity keys are not unique.")
    keys = tuple(_catalog_identity_key(identity) for identity in projection)
    _require_unique_keys(keys, "catalog identity")
    projected: list[ExternalSourceCatalogIdentity] = []
    inserted = updated = retained = 0
    for key, draft in zip(keys, projection, strict=True):
        identity = existing.pop(key, None)
        if identity is None:
            identity = _catalog_identity_record(draft)
            inserted += 1
        elif _update_changed_fields(identity, {"target_title": draft.target_title}):
            updated += 1
        else:
            retained += 1
        projected.append(identity)
    deleted = len(existing)
    record.catalog_identities[:] = projected
    return ExternalSourceRowDelta(inserted, updated, deleted, retained)


def _dependency_key(dependency: Any) -> tuple[str, ...]:
    return (
        dependency.target_source,
        dependency.lookup_kind,
        dependency.scope_source_key or "",
        (
            dependency.lookup_hash
            if isinstance(dependency, ExternalSourceResolutionDependency)
            else _lookup_hash(dependency.lookup_identity)
        ),
        dependency.lookup_identity,
    )


def _reconcile_resolution_dependencies(
    record: ExternalSourceDocument,
    document: "ParsedExternalSourceDocument",
) -> ExternalSourceRowDelta:
    existing = {
        _dependency_key(dependency): dependency
        for dependency in record.resolution_dependencies
    }
    if len(existing) != len(record.resolution_dependencies):
        raise RuntimeError("Stored external-source dependency keys are not unique.")
    keys = tuple(
        _dependency_key(dependency) for dependency in document.resolution_dependencies
    )
    _require_unique_keys(keys, "resolution dependency")
    projected: list[ExternalSourceResolutionDependency] = []
    inserted = retained = 0
    for key, draft in zip(keys, document.resolution_dependencies, strict=True):
        dependency = existing.pop(key, None)
        if dependency is None:
            dependency = _dependency_record(draft)
            inserted += 1
        else:
            retained += 1
        projected.append(dependency)
    deleted = len(existing)
    record.resolution_dependencies[:] = projected
    return ExternalSourceRowDelta(inserted=inserted, deleted=deleted, retained=retained)


def normalize_external_source_identity(value: object) -> str:
    """Normalize an exact page/title identity without changing BM25 content."""

    return " ".join(normalize_search_query(str(value or "").replace("_", " ")).split())


def _lookup_hash(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _catalog_identity_record(
    identity: "CatalogIdentityDraft",
) -> ExternalSourceCatalogIdentity:
    lookup = identity.lookup
    return ExternalSourceCatalogIdentity(
        target_source=lookup.target_source,
        lookup_kind=lookup.lookup_kind,
        lookup_identity=lookup.lookup_identity,
        lookup_hash=_lookup_hash(lookup.lookup_identity),
        scope_source_key=lookup.scope_source_key or "",
        target_source_key=identity.target_source_key,
        target_title=identity.target_title,
        target_section_key=identity.target_section_key or "",
    )


def _dependency_record(
    dependency: "ExternalSourceCatalogLookup",
) -> ExternalSourceResolutionDependency:
    return ExternalSourceResolutionDependency(
        target_source=dependency.target_source,
        lookup_kind=dependency.lookup_kind,
        lookup_identity=dependency.lookup_identity,
        lookup_hash=_lookup_hash(dependency.lookup_identity),
        scope_source_key=dependency.scope_source_key or "",
    )


def _existing_identity_projection(
    document: ExternalSourceDocument | None,
) -> tuple["CatalogIdentityDraft", ...]:
    if document is None:
        return ()
    if not document.catalog_identities:
        return legacy_reference_identity_projection(document)
    return tuple(
        _stored_identity_draft(identity) for identity in document.catalog_identities
    )


def _stored_identity_draft(
    identity: ExternalSourceCatalogIdentity,
) -> "CatalogIdentityDraft":
    from app.external_sources.contracts import (
        ExternalSourceCatalogIdentity as CatalogIdentityDraft,
        ExternalSourceCatalogLookup,
    )

    return CatalogIdentityDraft(
        lookup=ExternalSourceCatalogLookup(
            target_source=identity.target_source,  # type: ignore[arg-type]
            lookup_kind=identity.lookup_kind,  # type: ignore[arg-type]
            lookup_identity=identity.lookup_identity,
            scope_source_key=identity.scope_source_key or None,
        ),
        target_source_key=identity.target_source_key,
        target_title=identity.target_title,
        target_section_key=identity.target_section_key or None,
    )


def _draft_identity_targets(
    identities: tuple["CatalogIdentityDraft", ...],
) -> dict[tuple[str, str, str, str, str], set[tuple[str, str, str]]]:
    result: dict[tuple[str, str, str, str, str], set[tuple[str, str, str]]] = {}
    for identity in identities:
        lookup = identity.lookup
        key = (
            lookup.target_source,
            lookup.lookup_kind,
            lookup.scope_source_key or "",
            _lookup_hash(lookup.lookup_identity),
            lookup.lookup_identity,
        )
        result.setdefault(key, set()).add(
            (
                identity.target_source_key,
                identity.target_title,
                identity.target_section_key or "",
            )
        )
    return result
