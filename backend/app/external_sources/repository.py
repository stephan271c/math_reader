"""Persistence boundary for mutable external-source corpora."""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING

from datetime import UTC, datetime
from sqlalchemy import case, delete, select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.upsert import dialect_upsert_insert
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

    async def replace_document(
        self,
        document: "ParsedExternalSourceDocument",
        chunks: "tuple[ChunkDraft, ...]",
        *,
        embeddings: "tuple[tuple[float, ...], ...] | None" = None,
        content_hash: str | None = None,
        index_fingerprint: str = "pending-backfill",
    ) -> ExternalSourceDocument:
        """Replace one document and all authoritative/derived children."""

        source = ExternalSource(document.source).value
        if embeddings is not None and len(embeddings) != len(chunks):
            raise ValueError("External-source embedding count must match chunks.")
        for chunk in chunks:
            if not (
                0 <= chunk.start_offset < chunk.end_offset <= len(document.markdown)
            ):
                raise ValueError(
                    f"External-source chunk {chunk.chunk_key!r} exceeds its parent "
                    "Markdown."
                )
            if (
                document.markdown[chunk.start_offset : chunk.end_offset]
                != chunk.canonical_text
            ):
                raise ValueError(
                    f"External-source chunk {chunk.chunk_key!r} canonical text does "
                    "not match its parent Markdown slice."
                )
        await self.lock_projection_publication()
        existing = await self.session.scalar(
            select(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source == source,
                ExternalSourceDocument.source_key == document.source_key,
            )
            .options(
                selectinload(ExternalSourceDocument.catalog_identities),
                selectinload(ExternalSourceDocument.sections),
                selectinload(ExternalSourceDocument.nlab_aliases),
            )
        )
        old_identities = _existing_identity_projection(existing)
        identity_projection = reference_identity_projection(document)
        await self._invalidate_changed_identities(
            old_identities,
            identity_projection,
            replacing_source=source,
            replacing_source_key=document.source_key,
        )
        if existing is not None:
            await self.session.delete(existing)
            await self.session.flush()
        record = ExternalSourceDocument(
            source=source,
            source_key=document.source_key,
            title=document.title,
            normalized_title=normalize_external_source_identity(document.title),
            canonical_url=document.canonical_url,
            markdown=document.markdown,
            content_hash=content_hash
            or sha256(document.markdown.encode("utf-8")).hexdigest(),
            index_fingerprint=index_fingerprint,
        )
        record.sections = [
            ExternalSourceSection(
                section_key=section.key,
                kind=section.kind,
                title=section.title,
                heading_path=list(section.heading_path),
                parent_key=section.parent_key,
                ordinal=section.ordinal,
                start_offset=section.start_offset,
                end_offset=section.end_offset,
                tag=section.tag.upper() if section.tag else None,
                label=section.label,
                linked_section_keys=list(section.linked_section_keys),
            )
            for section in document.sections
        ]
        record.chunks = [
            ExternalSourceSearchChunk(
                chunk_key=chunk.chunk_key,
                represented_section_keys=list(chunk.represented_section_keys),
                kind=chunk.kind,
                heading_path=list(chunk.heading_path),
                model_text=chunk.model_text,
                search_text=chunk.search_text,
                start_offset=chunk.start_offset,
                end_offset=chunk.end_offset,
                embedding=(list(embeddings[index]) if embeddings is not None else None),
            )
            for index, chunk in enumerate(chunks)
        ]
        compact_targets = tuple(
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
        record.reference_edges = [
            ExternalSourceReferenceEdge(
                target_source=target_source,
                target_source_key=target_source_key,
                target_section_key=target_section_key,
            )
            for target_source, target_source_key, target_section_key in compact_targets
        ]
        if source == ExternalSource.NLAB.value:
            record.nlab_aliases = [
                ExternalSourceNlabAlias(alias=alias)
                for alias in dict.fromkeys(
                    occurrence.raw_target.strip()
                    for occurrence in document.link_occurrences
                    if occurrence.relation == "redirect_alias"
                    and occurrence.raw_target.strip()
                )
            ]
        record.catalog_identities = [
            _catalog_identity_record(identity) for identity in identity_projection
        ]
        record.resolution_dependencies = [
            _dependency_record(dependency)
            for dependency in document.resolution_dependencies
        ]
        self.session.add(record)
        await self.session.flush()
        return record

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
    ) -> None:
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
        record.catalog_identities.clear()
        record.resolution_dependencies.clear()
        await self.session.flush()
        record.catalog_identities = [
            _catalog_identity_record(identity) for identity in projection
        ]
        record.resolution_dependencies = [
            _dependency_record(dependency)
            for dependency in document.resolution_dependencies
        ]
        if observed_stale_generation is not None:
            await self.clear_projection_stale(
                document.source,
                document.source_key,
                observed_stale_generation,
            )
        await self.session.flush()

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
            state = await self.session.get(ExternalSourceSyncState, owner_source)
            if state is None:
                state = ExternalSourceSyncState(source=owner_source)
                self.session.add(state)
            state.next_run_at = now

    async def _upsert_projection_stale(
        self,
        owner_source: str,
        owner_source_key: str,
        generation: int,
    ) -> None:
        """Atomically retain the newest invalidation for one logical work key."""

        statement = dialect_upsert_insert(
            self.session, ExternalSourceProjectionStale
        ).values(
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
            statement = dialect_upsert_insert(
                self.session, ExternalSourceProjectionGeneration
            ).values(id=1, generation=0)
            await self.session.execute(
                statement.on_conflict_do_nothing(
                    index_elements=[ExternalSourceProjectionGeneration.id]
                )
            )
            await self.session.flush()
            state = await self.session.scalar(
                select(ExternalSourceProjectionGeneration)
                .where(ExternalSourceProjectionGeneration.id == 1)
                .with_for_update()
            )
        if state is None:  # pragma: no cover - guarded by the singleton upsert
            raise RuntimeError("External projection generation row was not created.")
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
            statement = statement.options(selectinload(ExternalSourceDocument.sections))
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
