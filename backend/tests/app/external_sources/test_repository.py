from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import replace

import pytest
from sqlalchemy import delete, event, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.external_sources.background_sync import ExternalSourceSyncStateService
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.contracts import ExternalSourceChunkingConfig
from app.external_sources.indexing import (
    ExternalSourcePublicationRaceError,
    PreparedExternalSourceDocument,
    external_source_publication_expectation,
)
from app.external_sources.models import (
    ExternalSourceCatalogIdentity,
    ExternalSourceProjectionGeneration,
    ExternalSourceProjectionStale,
    ExternalSourceResolutionDependency,
    ExternalSourceDocument,
    ExternalSourceNlabAlias,
    ExternalSourceReferenceEdge,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
    ExternalSourceSetting,
    ExternalSource,
)
from app.external_sources.parsing import parse_nlab_document, parse_stacks_document
from app.external_sources.references import (
    ExternalSourceReferenceCatalog,
    resolve_document_links,
)
from app.external_sources.catalog import stored_reference_catalog
from app.external_sources.wikipedia_sync import wikipedia_article_to_document
from app.external_sources.repository import ExternalSourceRepository
from app.external_sources.stored_projection import (
    publish_stored_projection_migration,
)
from app.settings.external_sources import ExternalSourceSettingsService


async def test_reconcile_loaded_document_uses_supplied_graph_without_reloading(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = parse_nlab_document(
        "pages/loaded/content.md", "Loaded graph.\n", title="Loaded"
    )
    chunks = build_external_source_chunks(document)
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(document, chunks)

    async with session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        await repository.lock_projection_publication()
        existing = await repository.load_document_for_publication(
            "nlab", document.source_key
        )
        assert existing is not None

        async def reject_reload(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("already-loaded reconciliation must not query again")

        monkeypatch.setattr(
            ExternalSourceRepository,
            "load_document_for_publication",
            reject_reload,
        )
        result = await repository.reconcile_loaded_document(
            existing,
            document,
            chunks,
            content_hash="loaded-content",
            index_fingerprint="loaded-index",
        )

    assert result.document.id == existing.id
    assert result.metrics.documents.updated == 1
    assert result.metrics.chunks.retained == len(chunks)


async def test_missing_projection_generation_fails_without_recreation(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session, session.begin():
        await session.execute(
            delete(ExternalSourceProjectionGeneration).where(
                ExternalSourceProjectionGeneration.id == 1
            )
        )

        with pytest.raises(
            RuntimeError,
            match="Canonical external projection generation row id=1 is missing",
        ):
            await ExternalSourceRepository(session).lock_projection_publication()

        assert await session.get(ExternalSourceProjectionGeneration, 1) is None


async def test_stored_projection_migration_owns_only_chunks_and_fences_exact_snapshot(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    catalog = ExternalSourceReferenceCatalog()
    catalog.add(
        source="nlab",
        lookup="Distinct target",
        title="Distinct target",
        source_key="pages/distinct-target/content.md",
    )
    canonical = resolve_document_links(
        parse_nlab_document(
            "pages/stored-migration/content.md",
            "!redirect [[Former stored title]]\n"
            "# Canonical section\nSee [[Distinct target]].\n",
            title="Canonical stored title",
            canonical_url="https://example.test/canonical-stored",
        ),
        catalog,
    )
    chunks = build_external_source_chunks(
        canonical,
        config=ExternalSourceChunkingConfig(soft_min_chars=0),
    )
    original_vectors = tuple((1.0,) * 1024 for _chunk in chunks)

    async with session_factory() as session:
        await ExternalSourceSettingsService(session).list()
        setting = await session.get(ExternalSourceSetting, "nlab")
        assert setting is not None
        lease_token = await ExternalSourceSyncStateService(session).acquire_lease(
            "nlab"
        )
        assert lease_token is not None
        await ExternalSourceRepository(session).replace_document(
            canonical,
            chunks,
            embeddings=original_vectors,
            content_hash="canonical-content-hash",
            index_fingerprint="stored-old-index",
        )
        preference_version = setting.preference_version
        await session.commit()

    def parser_owned_projection(record: ExternalSourceDocument) -> tuple[object, ...]:
        return (
            record.title,
            record.normalized_title,
            record.canonical_url,
            record.markdown,
            record.content_hash,
            tuple(
                sorted(
                    (
                        section.section_key,
                        section.id,
                        section.kind,
                        section.title,
                        tuple(section.heading_path),
                        section.parent_key,
                        section.ordinal,
                        section.start_offset,
                        section.end_offset,
                        section.tag,
                        section.label,
                        tuple(section.linked_section_keys),
                    )
                    for section in record.sections
                )
            ),
            tuple(
                sorted(
                    (
                        identity.lookup_kind,
                        identity.lookup_identity,
                        identity.target_source_key,
                        identity.target_section_key,
                        identity.id,
                        identity.target_source,
                        identity.lookup_hash,
                        identity.scope_source_key,
                        identity.target_title,
                    )
                    for identity in record.catalog_identities
                )
            ),
            tuple(sorted((alias.alias, alias.id) for alias in record.nlab_aliases)),
            tuple(
                sorted(
                    (
                        edge.target_source,
                        edge.target_source_key,
                        edge.target_section_key or "",
                        edge.id,
                    )
                    for edge in record.reference_edges
                )
            ),
            tuple(
                sorted(
                    (
                        dependency.target_source,
                        dependency.lookup_kind,
                        dependency.lookup_identity,
                        dependency.scope_source_key,
                        dependency.id,
                        dependency.lookup_hash,
                    )
                    for dependency in record.resolution_dependencies
                )
            ),
        )

    def owned_projection(record: ExternalSourceDocument) -> tuple[object, ...]:
        return (
            record.index_fingerprint,
            tuple(
                sorted(
                    (
                        chunk.chunk_key,
                        chunk.id,
                        tuple(chunk.represented_section_keys),
                        chunk.kind,
                        tuple(chunk.heading_path),
                        chunk.model_text,
                        chunk.display_markdown,
                        chunk.search_text,
                        chunk.start_offset,
                        chunk.end_offset,
                        tuple(float(value) for value in chunk.embedding),
                    )
                    for chunk in record.chunks
                )
            ),
        )

    async with session_factory() as session:
        existing = await ExternalSourceRepository(
            session
        ).load_document_for_publication("nlab", canonical.source_key)
        assert existing is not None
        assert existing.sections
        assert existing.catalog_identities
        assert existing.nlab_aliases
        assert existing.reference_edges
        assert existing.resolution_dependencies
        expectation = external_source_publication_expectation(existing)
        preserved_projection = parser_owned_projection(existing)

    migrated_document = replace(
        canonical,
        title="Publisher must not store this title",
        canonical_url="https://example.test/must-not-publish",
        sections=(),
        link_occurrences=(),
        resolution_dependencies=(),
        identity_projection=None,
    )
    migrated_chunks = tuple(
        replace(
            chunk,
            model_text=f"migration model projection {index}",
            display_markdown=f"migration display projection {index}",
            search_text=f"migration search projection {index}",
        )
        for index, chunk in enumerate(chunks)
    )
    migrated_vectors = tuple((2.0,) * 1024 for _chunk in migrated_chunks)
    prepared = PreparedExternalSourceDocument(
        document=migrated_document,
        chunks=migrated_chunks,
        embeddings=migrated_vectors,
        content_hash="publisher-must-not-store-this-content-hash",
        index_fingerprint="stored-migrated-index",
    )

    await publish_stored_projection_migration(
        session_factory,
        source=ExternalSource.NLAB,
        prepared=prepared,
        expectation=expectation,
        lease_token=lease_token,
        preference_version=preference_version,
    )

    async with session_factory() as session:
        migrated = await ExternalSourceRepository(
            session
        ).load_document_for_publication("nlab", canonical.source_key)
        assert migrated is not None
        assert parser_owned_projection(migrated) == preserved_projection
        assert migrated.index_fingerprint == "stored-migrated-index"
        assert {
            chunk.chunk_key: (
                chunk.model_text,
                chunk.display_markdown,
                chunk.search_text,
                tuple(float(value) for value in chunk.embedding),
            )
            for chunk in migrated.chunks
        } == {
            chunk.chunk_key: (
                chunk.model_text,
                chunk.display_markdown,
                chunk.search_text,
                vector,
            )
            for chunk, vector in zip(migrated_chunks, migrated_vectors, strict=True)
        }
        raced_expectation = external_source_publication_expectation(migrated)

    async with session_factory() as session, session.begin():
        raced = await session.scalar(
            select(ExternalSourceSearchChunk)
            .join(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source == "nlab",
                ExternalSourceDocument.source_key == canonical.source_key,
            )
            .order_by(ExternalSourceSearchChunk.chunk_key)
            .limit(1)
        )
        assert raced is not None
        raced.model_text = f"{raced.model_text} raced"

    async with session_factory() as session:
        raced = await ExternalSourceRepository(session).load_document_for_publication(
            "nlab", canonical.source_key
        )
        assert raced is not None
        owned_after_race = owned_projection(raced)

    rejected_chunks = tuple(
        replace(chunk, model_text=f"rejected projection {index}")
        for index, chunk in enumerate(migrated_chunks)
    )
    rejected = replace(
        prepared,
        chunks=rejected_chunks,
        embeddings=tuple((3.0,) * 1024 for _chunk in rejected_chunks),
        index_fingerprint="must-not-publish-raced-index",
    )
    with pytest.raises(
        ExternalSourcePublicationRaceError,
        match="Stored external-source inputs changed",
    ):
        await publish_stored_projection_migration(
            session_factory,
            source=ExternalSource.NLAB,
            prepared=rejected,
            expectation=raced_expectation,
            lease_token=lease_token,
            preference_version=preference_version,
        )

    async with session_factory() as session:
        rejected_current = await ExternalSourceRepository(
            session
        ).load_document_for_publication("nlab", canonical.source_key)
        assert rejected_current is not None
        assert parser_owned_projection(rejected_current) == preserved_projection
        assert owned_projection(rejected_current) == owned_after_race


async def test_replace_document_is_idempotent_and_preserves_complete_projection(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = "Lead with $\\mathbb{R}$.\n\n# Definition\nExact content.\n"
    document = parse_nlab_document("pages/real.md", source)
    chunks = build_external_source_chunks(document)

    async with session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        await repository.replace_document(document, chunks)
        await repository.replace_document(document, chunks)

    async with session_factory() as session:
        stored = await ExternalSourceRepository(session).get_document(
            ExternalSource.NLAB, "pages/real.md"
        )
        assert stored is not None
        assert stored.markdown == source
        assert [chunk.display_markdown for chunk in stored.chunks] == [
            chunk.display_markdown for chunk in chunks
        ]
        assert all(
            section.content
            == stored.markdown[section.start_offset : section.end_offset]
            for section in stored.sections
        )
        assert len(stored.sections) == len(document.sections)
        assert (
            await session.scalar(
                select(func.count()).select_from(ExternalSourceDocument)
            )
            == 1
        )
        assert await session.scalar(
            select(func.count()).select_from(ExternalSourceSection)
        ) == len(document.sections)
        assert await session.scalar(
            select(func.count()).select_from(ExternalSourceSearchChunk)
        ) == len(chunks)


async def test_differential_publication_preserves_stable_rows_and_vector_columns(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    catalog = ExternalSourceReferenceCatalog()
    catalog.add(
        source="nlab",
        lookup="Synthetic_fixture_target",
        title="Synthetic_fixture_target",
        source_key="pages/target/content.md",
    )
    document = resolve_document_links(
        parse_nlab_document(
            "pages/differential/content.md",
            "!redirect [[Former differential]]\n"
            "# First\nFirst body. See [[Target]].\n\n# Second\nSecond body.\n",
            title="Differential",
        ),
        catalog,
    )
    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0),
    )
    assert len(chunks) == 2
    embeddings = tuple(
        tuple(float(index + 1) for _ in range(1024))
        for index, _chunk in enumerate(chunks)
    )

    async with session_factory() as session, session.begin():
        first = await ExternalSourceRepository(session).reconcile_document(
            document,
            chunks,
            embeddings=embeddings,
            content_hash="first-input",
            index_fingerprint="first-index",
        )
        document_id = first.document.id
        section_ids = {
            section.section_key: section.id for section in first.document.sections
        }
        chunk_ids = {chunk.chunk_key: chunk.id for chunk in first.document.chunks}
        identity_ids = {
            (
                identity.lookup_kind,
                identity.lookup_identity,
                identity.target_source_key,
                identity.target_section_key,
            ): identity.id
            for identity in first.document.catalog_identities
        }
        alias_ids = {alias.alias: alias.id for alias in first.document.nlab_aliases}
        edge_ids = {
            (
                edge.target_source,
                edge.target_source_key,
                edge.target_section_key,
            ): edge.id
            for edge in first.document.reference_edges
        }
        dependency_ids = {
            (
                dependency.target_source,
                dependency.lookup_kind,
                dependency.lookup_identity,
                dependency.scope_source_key,
            ): dependency.id
            for dependency in first.document.resolution_dependencies
        }
        assert first.metrics.documents.inserted == 1
        assert first.metrics.sections.inserted == len(document.sections)
        assert first.metrics.chunks.inserted == len(chunks)
        assert first.metrics.vectors.inserted == len(chunks)

    display_changed = replace(
        chunks[1], display_markdown=f"{chunks[1].display_markdown}\nPreview only."
    )
    projected = (display_changed, chunks[0])
    projected_embeddings = (embeddings[1], embeddings[0])
    statements: list[str] = []

    def record_statement(
        _connection: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: bool,
    ) -> None:
        statements.append(" ".join(statement.casefold().split()))

    async with session_factory() as session:
        bind = session.get_bind()
    event.listen(bind, "before_cursor_execute", record_statement)
    try:
        async with session_factory() as session, session.begin():
            record = await ExternalSourceRepository(session).get_document(
                "nlab", document.source_key
            )
            assert record is not None
            metrics = await ExternalSourceRepository(session).replace_document_chunks(
                record,
                projected,
                embeddings=projected_embeddings,
                index_fingerprint="display-index",
            )
            assert metrics.documents.updated == 1
            assert metrics.chunks.updated == 1
            assert metrics.chunks.retained == 1
            assert metrics.vectors.updated == 0
            assert metrics.vectors.retained == 2
    finally:
        event.remove(bind, "before_cursor_execute", record_statement)

    chunk_updates = [
        statement
        for statement in statements
        if statement.startswith("update external_source_search_chunks")
    ]
    assert len(chunk_updates) == 1
    assert "display_markdown" in chunk_updates[0]
    assert "embedding" not in chunk_updates[0]

    async with session_factory() as session, session.begin():
        exact = await ExternalSourceRepository(session).reconcile_document(
            document,
            projected,
            embeddings=projected_embeddings,
            content_hash="first-input",
            index_fingerprint="display-index",
        )
        assert exact.document.id == document_id
        assert exact.metrics.documents.retained == 1
        assert exact.metrics.sections.retained == len(document.sections)
        assert exact.metrics.chunks.retained == len(chunks)
        assert exact.metrics.vectors.retained == len(chunks)
        assert exact.metrics.catalog_identities.retained == len(identity_ids)
        assert exact.metrics.aliases.retained == len(alias_ids)
        assert exact.metrics.reference_edges.retained == len(edge_ids)
        assert exact.metrics.resolution_dependencies.retained == len(dependency_ids)
        assert {
            (
                identity.lookup_kind,
                identity.lookup_identity,
                identity.target_source_key,
                identity.target_section_key,
            ): identity.id
            for identity in exact.document.catalog_identities
        } == identity_ids
        assert {
            alias.alias: alias.id for alias in exact.document.nlab_aliases
        } == alias_ids
        assert {
            (
                edge.target_source,
                edge.target_source_key,
                edge.target_section_key,
            ): edge.id
            for edge in exact.document.reference_edges
        } == edge_ids
        assert {
            (
                dependency.target_source,
                dependency.lookup_kind,
                dependency.lookup_identity,
                dependency.scope_source_key,
            ): dependency.id
            for dependency in exact.document.resolution_dependencies
        } == dependency_ids

    changed_document = resolve_document_links(
        parse_nlab_document(
            "pages/differential/content.md",
            "!redirect [[Former differential]]\n"
            "# First\nFirst edit. See [[Target]].\n\n# Second\nSecond body.\n",
            title="Differential",
        ),
        catalog,
    )
    changed_chunks = build_external_source_chunks(
        changed_document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0),
    )
    changed_chunks = (
        changed_chunks[0],
        replace(
            changed_chunks[1],
            display_markdown=f"{changed_chunks[1].display_markdown}\nPreview only.",
        ),
    )
    changed_embeddings = (
        tuple(3.0 for _ in range(1024)),
        embeddings[1],
    )
    async with session_factory() as session, session.begin():
        changed = await ExternalSourceRepository(session).reconcile_document(
            changed_document,
            changed_chunks,
            embeddings=changed_embeddings,
            content_hash="changed-input",
            index_fingerprint="display-index",
        )
        assert changed.document.id == document_id
        assert changed.metrics.chunks.updated == 1
        assert changed.metrics.chunks.retained == 1
        assert changed.metrics.vectors.updated == 1
        assert changed.metrics.vectors.retained == 1
        assert {chunk.chunk_key: chunk.id for chunk in changed.document.chunks} == (
            chunk_ids
        )

    async with session_factory() as session:
        stored = await ExternalSourceRepository(session).get_document(
            "nlab", document.source_key
        )
        assert stored is not None and stored.id == document_id
        assert {section.section_key: section.id for section in stored.sections} == (
            section_ids
        )
        assert {chunk.chunk_key: chunk.id for chunk in stored.chunks} == chunk_ids
        assert {
            chunk.chunk_key: tuple(float(value) for value in chunk.embedding)
            for chunk in stored.chunks
        } == {
            chunks[0].chunk_key: embeddings[0],
            chunks[1].chunk_key: embeddings[1],
        }

    async with session_factory() as session, session.begin():
        stored = await ExternalSourceRepository(session).get_document(
            "nlab", document.source_key
        )
        assert stored is not None
        removal = await ExternalSourceRepository(session).replace_document_chunks(
            stored,
            (changed_chunks[0],),
            embeddings=(changed_embeddings[0],),
            index_fingerprint="removed-index",
        )
        assert removal.chunks.deleted == 1
        assert removal.chunks.retained == 1
        assert removal.vectors.deleted == 1
        assert removal.vectors.retained == 1

    async with session_factory() as session:
        remaining = await ExternalSourceRepository(session).get_document(
            "nlab", document.source_key
        )
        assert remaining is not None and remaining.id == document_id
        assert [(chunk.chunk_key, chunk.id) for chunk in remaining.chunks] == [
            (changed_chunks[0].chunk_key, chunk_ids[changed_chunks[0].chunk_key])
        ]


async def test_replace_document_rejects_invalid_chunk_slices_before_deleting_current(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document = parse_nlab_document("pages/slice.md", "# Slice\nExact content.\n")
    chunks = build_external_source_chunks(document)
    async with session_factory() as session, session.begin():
        stored = await ExternalSourceRepository(session).replace_document(
            document, chunks
        )
        stored_id = stored.id

    invalid_chunks = (
        replace(chunks[0], canonical_text="tampered"),
        replace(chunks[0], end_offset=len(document.markdown) + 1),
    )
    async with session_factory() as session:
        repository = ExternalSourceRepository(session)
        for invalid in invalid_chunks:
            with pytest.raises(ValueError, match="chunk"):
                await repository.replace_document(document, (invalid,))
        current = await repository.get_document("nlab", document.source_key)
        assert current is not None and current.id == stored_id


async def test_page_reference_edge_uniqueness_treats_null_section_as_equal(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document = parse_nlab_document("pages/duplicate-edge.md", "Duplicate edge.\n")
    async with session_factory() as session:
        stored = await ExternalSourceRepository(session).replace_document(
            document, build_external_source_chunks(document)
        )
        stored.reference_edges.extend(
            ExternalSourceReferenceEdge(
                target_source="nlab",
                target_source_key="pages/target.md",
                target_section_key=None,
            )
            for _ in range(2)
        )
        with pytest.raises(IntegrityError):
            await session.flush()


async def test_document_references_are_one_compact_document_edge_projection(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    catalog = ExternalSourceReferenceCatalog()
    for title in ("Alpha", "Beta", "Gamma"):
        catalog.add(
            source="nlab",
            lookup=title,
            title=title,
            source_key=f"pages/{title.casefold()}/content.md",
        )

    document = resolve_document_links(
        parse_nlab_document(
            "pages/source/content.md",
            "# First\n[[Beta]] and [[Alpha]].\n\n# Second\n[[Alpha]] and [[Gamma]].\n",
            title="Source",
        ),
        catalog,
    )
    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0),
    )
    assert len(chunks) == 2

    async with session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        await repository.replace_document(document, chunks)

    async with session_factory() as session:
        repository = ExternalSourceRepository(session)
        assert await repository.document_references("nlab", document.source_key) == (
            {
                "source": "nlab",
                "article": "pages/alpha/content.md",
            },
            {
                "source": "nlab",
                "article": "pages/beta/content.md",
            },
            {
                "source": "nlab",
                "article": "pages/gamma/content.md",
            },
        )


async def test_republishing_with_new_chunk_boundaries_only_changes_membership(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    catalog = ExternalSourceReferenceCatalog()
    for title in ("Alpha", "Beta"):
        catalog.add(
            source="nlab",
            lookup=title,
            title=title,
            source_key=f"pages/{title.casefold()}/content.md",
        )
    document = resolve_document_links(
        parse_nlab_document(
            "pages/rechunk/content.md",
            "# Parent\nIntro.\n## First\n[[Alpha]]\n"
            + "a" * 60
            + "\n## Second\n[[Beta]]\n"
            + "b" * 60
            + "\n",
            title="Rechunk",
        ),
        catalog,
    )
    split_chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(
            soft_min_chars=0,
            soft_max_chars=1_000,
        ),
    )
    combined_chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(
            soft_min_chars=500,
            soft_max_chars=1_000,
        ),
    )
    assert [len(chunk.references) for chunk in split_chunks] == [0, 1, 1]
    assert [len(chunk.references) for chunk in combined_chunks] == [2]

    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(document, split_chunks)
    async with session_factory() as session:
        split_targets = tuple(
            (
                await session.execute(
                    select(
                        ExternalSourceReferenceEdge.target_source,
                        ExternalSourceReferenceEdge.target_source_key,
                        ExternalSourceReferenceEdge.target_section_key,
                    ).order_by(ExternalSourceReferenceEdge.target_source_key)
                )
            ).all()
        )

    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            document,
            combined_chunks,
        )
    async with session_factory() as session:
        combined_targets = tuple(
            (
                await session.execute(
                    select(
                        ExternalSourceReferenceEdge.target_source,
                        ExternalSourceReferenceEdge.target_source_key,
                        ExternalSourceReferenceEdge.target_section_key,
                    ).order_by(ExternalSourceReferenceEdge.target_source_key)
                )
            ).all()
        )

    assert combined_targets == split_targets


def test_external_source_repository_has_no_reverse_graph_contract() -> None:
    assert not hasattr(ExternalSourceRepository, "used_by")
    assert not hasattr(ExternalSourceReferenceEdge, "source_chunk_keys")
    assert set(ExternalSourceDocument.__table__.columns.keys()) == {
        "id",
        "source",
        "source_key",
        "title",
        "normalized_title",
        "canonical_url",
        "markdown",
        "content_hash",
        "index_fingerprint",
    }
    assert set(ExternalSourceSection.__table__.columns.keys()) == {
        "id",
        "document_id",
        "section_key",
        "kind",
        "title",
        "heading_path",
        "parent_key",
        "ordinal",
        "start_offset",
        "end_offset",
        "tag",
        "label",
        "linked_section_keys",
    }
    assert set(ExternalSourceSearchChunk.__table__.columns.keys()) == {
        "id",
        "document_id",
        "chunk_key",
        "represented_section_keys",
        "kind",
        "heading_path",
        "model_text",
        "display_markdown",
        "search_text",
        "start_offset",
        "end_offset",
        "embedding",
    }
    assert set(ExternalSourceReferenceEdge.__table__.columns.keys()) == {
        "id",
        "document_id",
        "target_source",
        "target_source_key",
        "target_section_key",
    }
    assert set(ExternalSourceNlabAlias.__table__.columns.keys()) == {
        "id",
        "document_id",
        "alias",
    }


async def test_tag_resolution_returns_owning_document_statement_and_proof(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = r"""\section{Maps}
\begin{lemma}\label{lemma-map}A map $X \to Y$.\end{lemma}
\begin{proof}The proof.\end{proof}
"""
    document = parse_stacks_document(
        "fixture-maps.tex", source, tags={"lemma-map": "Z1AB"}
    )

    async with session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        await repository.replace_document(
            document, build_external_source_chunks(document)
        )

    async with session_factory() as session:
        resolved = await ExternalSourceRepository(session).get_tagged_document_section(
            "z1ab"
        )
        assert resolved is not None
        stored_document, statement, linked = resolved
        assert stored_document.source_key == "fixture-maps.tex"
        assert statement.tag == "Z1AB"
        assert [section.kind for section in linked] == ["proof"]


async def test_exact_tag_resolution_covers_heading_equation_and_item(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = r"""\section{Tagged}\label{section-tagged}
\begin{equation}\label{equation-tagged}x=y\end{equation}
\begin{enumerate}
\item\label{item-tagged}One.
\item Two.
\end{enumerate}
"""
    document = parse_stacks_document(
        "tagged.tex",
        source,
        tags={
            "section-tagged": "ZD01",
            "equation-tagged": "ZD02",
            "item-tagged": "ZD03",
        },
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            document,
            build_external_source_chunks(document),
        )

    async with session_factory() as session:
        repository = ExternalSourceRepository(session)
        resolved = {
            tag: await repository.get_tagged_document_section(tag)
            for tag in ("zd01", "zd02", "zd03")
        }
        assert all(value is not None for value in resolved.values())
        assert resolved["zd01"][1].kind == "section"  # type: ignore[index]
        assert resolved["zd02"][1].kind == "tagged_equation"  # type: ignore[index]
        assert resolved["zd03"][1].kind == "tagged_item"  # type: ignore[index]


async def test_target_identity_change_invalidates_only_dependent_documents(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    target = wikipedia_article_to_document(
        "Synthetic_fixture_target", "Target title", "<p>Target text.</p>"
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            target, build_external_source_chunks(target)
        )
    async with session_factory() as session:
        catalog = await stored_reference_catalog(session)
    dependent = resolve_document_links(
        parse_nlab_document(
            "pages/dependent/content.md",
            "See [target](https://en.wikipedia.org/wiki/Synthetic_fixture_target).\n",
            title="Dependent",
        ),
        catalog,
    )
    unrelated = parse_nlab_document(
        "pages/unrelated/content.md", "No references.\n", title="Unrelated"
    )
    async with session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        await repository.replace_document(
            dependent, build_external_source_chunks(dependent)
        )
        await repository.replace_document(
            unrelated, build_external_source_chunks(unrelated)
        )
    renamed = wikipedia_article_to_document(
        "Synthetic_fixture_target", "Renamed target", "<p>Target text.</p>"
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            renamed, build_external_source_chunks(renamed)
        )
    async with session_factory() as session:
        stale = list(await session.scalars(select(ExternalSourceProjectionStale)))
        dependencies = list(
            await session.scalars(select(ExternalSourceResolutionDependency))
        )
    assert [(row.owner_source, row.owner_source_key) for row in stale] == [
        ("nlab", dependent.source_key)
    ]
    assert dependencies


async def test_many_identity_changes_use_one_dependency_query_and_deduplicate_owner(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    section_count = 24
    old_target = parse_nlab_document(
        "pages/target/content.md",
        "".join(
            f"# Old section {index}\nOld {index}.\n" for index in range(section_count)
        ),
        title="Synthetic_fixture_target",
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            old_target, build_external_source_chunks(old_target)
        )
    async with session_factory() as session:
        catalog = await stored_reference_catalog(session)
    dependent = resolve_document_links(
        parse_nlab_document(
            "pages/dependent/content.md",
            "\n".join(
                f"[[Target#Old section {index}]]" for index in range(section_count)
            ),
            title="Dependent",
        ),
        catalog,
    )
    assert all(
        occurrence.resolution_status == "resolved"
        for occurrence in dependent.link_occurrences
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            dependent, build_external_source_chunks(dependent)
        )

    new_target = parse_nlab_document(
        old_target.source_key,
        "".join(
            f"# New section {index}\nNew {index}.\n" for index in range(section_count)
        ),
        title="Synthetic_fixture_target",
    )
    statements: list[str] = []

    def record_statement(
        _connection: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: bool,
    ) -> None:
        statements.append(" ".join(statement.casefold().split()))

    async with session_factory() as session, session.begin():
        bind = session.get_bind()
        event.listen(bind, "before_cursor_execute", record_statement)
        try:
            await ExternalSourceRepository(session).replace_document(
                new_target, build_external_source_chunks(new_target)
            )
        finally:
            event.remove(bind, "before_cursor_execute", record_statement)

    dependency_queries = [
        statement
        for statement in statements
        if statement.startswith("select")
        and "external_source_resolution_dependencies" in statement
    ]
    identity_queries = [
        statement
        for statement in statements
        if statement.startswith("select")
        and "external_source_catalog_identities" in statement
    ]
    assert len(dependency_queries) == 1
    assert len(identity_queries) == 1
    async with session_factory() as session:
        stale = list(await session.scalars(select(ExternalSourceProjectionStale)))
        generation_before = await session.get(ExternalSourceProjectionGeneration, 1)
        assert generation_before is not None
        generation_value = generation_before.generation
    assert [(row.owner_source, row.owner_source_key) for row in stale] == [
        ("nlab", dependent.source_key)
    ]

    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            new_target, build_external_source_chunks(new_target)
        )
    async with session_factory() as session:
        generation_after = await session.get(ExternalSourceProjectionGeneration, 1)
    assert generation_after is not None
    assert generation_after.generation == generation_value


async def test_hash_equal_identity_different_dependency_does_not_cross_invalidate(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    unresolved_documents = {
        name: resolve_document_links(
            parse_nlab_document(
                f"pages/{name.casefold()}/content.md",
                f"See [[{name}]].\n",
                title=f"{name} owner",
            ),
            ExternalSourceReferenceCatalog(),
        )
        for name in ("Synthetic_missing_entry", "Other")
    }
    async with session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        for document in unresolved_documents.values():
            await repository.replace_document(
                document, build_external_source_chunks(document)
            )

    async with session_factory() as session, session.begin():
        missing_exact = await session.scalar(
            select(ExternalSourceResolutionDependency)
            .join(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source_key
                == unresolved_documents["Synthetic_missing_entry"].source_key,
                ExternalSourceResolutionDependency.lookup_kind == "exact",
            )
        )
        other_exact = await session.scalar(
            select(ExternalSourceResolutionDependency)
            .join(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source_key
                == unresolved_documents["Other"].source_key,
                ExternalSourceResolutionDependency.lookup_kind == "exact",
            )
        )
        assert missing_exact is not None and other_exact is not None
        other_exact.lookup_hash = missing_exact.lookup_hash

    target = parse_nlab_document(
        "pages/target/content.md", "Now admitted.\n", title="Synthetic_missing_entry"
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            target, build_external_source_chunks(target)
        )
    async with session_factory() as session:
        stale = list(await session.scalars(select(ExternalSourceProjectionStale)))
    assert [(row.owner_source, row.owner_source_key) for row in stale] == [
        ("nlab", unresolved_documents["Synthetic_missing_entry"].source_key)
    ]


@pytest.mark.parametrize(
    ("old_markdown", "old_title", "lookup", "new_markdown", "new_title"),
    (
        ("Old page.\n", "Former title", "Former title", "Old page.\n", "New title"),
        (
            "# Former section\nOld section.\n",
            "Synthetic_fixture_target",
            "Target#Former section",
            "# New section\nNew section.\n",
            "Synthetic_fixture_target",
        ),
        (
            "!redirect [[Former alias]]\nCurrent page.\n",
            "Synthetic_fixture_target",
            "Former alias",
            "Current page.\n",
            "Synthetic_fixture_target",
        ),
    ),
)
async def test_first_reconciliation_uses_legacy_identity_projection_for_removals(
    session_factory: async_sessionmaker[AsyncSession],
    old_markdown: str,
    old_title: str,
    lookup: str,
    new_markdown: str,
    new_title: str,
) -> None:
    target_key = "pages/target/content.md"
    old_target = parse_nlab_document(target_key, old_markdown, title=old_title)
    async with session_factory() as session, session.begin():
        stored_target = await ExternalSourceRepository(session).replace_document(
            old_target, build_external_source_chunks(old_target)
        )
        target_id = stored_target.id

    async with session_factory() as session:
        catalog = await stored_reference_catalog(session)
    dependent = resolve_document_links(
        parse_nlab_document(
            "pages/dependent/content.md",
            f"See [[{lookup}]].\n",
            title="Dependent",
        ),
        catalog,
    )
    assert dependent.link_occurrences[0].resolution_status == "resolved"
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            dependent, build_external_source_chunks(dependent)
        )
        await session.execute(
            delete(ExternalSourceCatalogIdentity).where(
                ExternalSourceCatalogIdentity.document_id == target_id
            )
        )

    new_target = parse_nlab_document(target_key, new_markdown, title=new_title)
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            new_target, build_external_source_chunks(new_target)
        )

    async with session_factory() as session:
        stale = await session.get(
            ExternalSourceProjectionStale,
            ("nlab", dependent.source_key),
        )
    assert stale is not None


async def test_new_target_invalidates_unresolved_lookup_and_generation_clear_is_cas(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    unresolved = resolve_document_links(
        parse_nlab_document(
            "pages/source/content.md",
            "See [missing](https://en.wikipedia.org/wiki/Synthetic_missing_entry).\n",
            title="Source",
        ),
        ExternalSourceReferenceCatalog(),
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            unresolved, build_external_source_chunks(unresolved)
        )
    target = wikipedia_article_to_document("Synthetic_missing_entry", "Synthetic_missing_entry", "<p>Now admitted.</p>")
    async with session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        await repository.replace_document(target, build_external_source_chunks(target))
    async with session_factory() as session:
        first = await session.get(
            ExternalSourceProjectionStale, ("nlab", unresolved.source_key)
        )
        assert first is not None
        first_generation = first.generation

    renamed = wikipedia_article_to_document(
        "Synthetic_missing_entry", "Missing renamed", "<p>Now admitted.</p>"
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            renamed, build_external_source_chunks(renamed)
        )
    async with session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        assert not await repository.clear_projection_stale(
            "nlab", unresolved.source_key, first_generation
        )
        current = await session.get(
            ExternalSourceProjectionStale, ("nlab", unresolved.source_key)
        )
        assert current is not None and current.generation > first_generation


async def test_metadata_refresh_cannot_clear_a_newer_observed_invalidation(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    target = wikipedia_article_to_document(
        "Synthetic_fixture_target", "Target title", "<p>Target text.</p>"
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            target, build_external_source_chunks(target)
        )
    async with session_factory() as session:
        catalog = await stored_reference_catalog(session)
    source_document = parse_nlab_document(
        "pages/source/content.md",
        "See [target](https://en.wikipedia.org/wiki/Synthetic_fixture_target).\n",
        title="Source",
    )
    dependent = resolve_document_links(source_document, catalog)
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            dependent, build_external_source_chunks(dependent)
        )

    first_rename = wikipedia_article_to_document(
        "Synthetic_fixture_target", "First rename", "<p>Target text.</p>"
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            first_rename, build_external_source_chunks(first_rename)
        )
    async with session_factory() as session:
        observed = await session.get(
            ExternalSourceProjectionStale, ("nlab", dependent.source_key)
        )
        assert observed is not None
        observed_generation = observed.generation

    second_rename = wikipedia_article_to_document(
        "Synthetic_fixture_target", "Second rename", "<p>Target text.</p>"
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            second_rename, build_external_source_chunks(second_rename)
        )
    async with session_factory() as session:
        catalog = await stored_reference_catalog(session)
    refreshed = resolve_document_links(source_document, catalog)
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).refresh_projection_metadata(
            refreshed,
            observed_stale_generation=observed_generation,
        )

    async with session_factory() as session:
        current = await session.get(
            ExternalSourceProjectionStale, ("nlab", dependent.source_key)
        )
    assert current is not None
    assert current.generation > observed_generation


async def test_newer_projection_invalidation_survives_concurrent_generation_clear(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    owner_source = "nlab"
    owner_source_key = "pages/racing/content.md"
    observed_generation = 7
    newer_generation = 8
    async with session_factory() as session, session.begin():
        session.add(
            ExternalSourceProjectionStale(
                owner_source=owner_source,
                owner_source_key=owner_source_key,
                generation=observed_generation,
            )
        )

    insert_started = asyncio.Event()
    event_loop = asyncio.get_running_loop()

    def record_stale_upsert(
        _connection: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: bool,
    ) -> None:
        if (
            statement.lstrip()
            .upper()
            .startswith("INSERT INTO EXTERNAL_SOURCE_PROJECTION_STALE")
        ):
            event_loop.call_soon_threadsafe(insert_started.set)

    async with session_factory() as clearing_session:
        bind = clearing_session.get_bind()
        event.listen(bind, "before_cursor_execute", record_stale_upsert)
        mark_task: asyncio.Task[None] | None = None
        try:
            await clearing_session.begin()
            assert await ExternalSourceRepository(
                clearing_session
            ).clear_projection_stale(
                owner_source,
                owner_source_key,
                observed_generation,
            )

            async def mark_newer_generation() -> None:
                async with session_factory() as invalidating_session:
                    async with invalidating_session.begin():
                        await ExternalSourceRepository(
                            invalidating_session
                        )._upsert_projection_stale(
                            owner_source,
                            owner_source_key,
                            newer_generation,
                        )

            mark_task = asyncio.create_task(mark_newer_generation())
            await asyncio.wait_for(insert_started.wait(), timeout=1)
            await asyncio.sleep(0)
            assert not mark_task.done()
            await clearing_session.commit()
            await asyncio.wait_for(mark_task, timeout=5)
        finally:
            event.remove(bind, "before_cursor_execute", record_stale_upsert)
            if mark_task is not None and not mark_task.done():
                mark_task.cancel()
                with suppress(asyncio.CancelledError):
                    await mark_task

    async with session_factory() as session:
        current = await session.get(
            ExternalSourceProjectionStale,
            (owner_source, owner_source_key),
        )
    assert current is not None
    assert current.generation == newer_generation

    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session)._upsert_projection_stale(
            owner_source,
            owner_source_key,
            observed_generation,
        )
    async with session_factory() as session:
        current = await session.get(
            ExternalSourceProjectionStale,
            (owner_source, owner_source_key),
        )
    assert current is not None
    assert current.generation == newer_generation


async def test_removing_one_ambiguous_candidate_invalidates_the_lookup(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    targets = (
        parse_nlab_document("pages/first/content.md", "First.\n", title="Duplicate"),
        parse_nlab_document("pages/second/content.md", "Second.\n", title="Duplicate"),
    )
    async with session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        for target in targets:
            await repository.replace_document(
                target, build_external_source_chunks(target)
            )
    async with session_factory() as session:
        catalog = await stored_reference_catalog(session)
    source = resolve_document_links(
        parse_nlab_document(
            "pages/source/content.md", "See [[Duplicate]].\n", title="Source"
        ),
        catalog,
    )
    assert source.link_occurrences[0].resolution_status == "ambiguous"
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            source, build_external_source_chunks(source)
        )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).delete_document(
            "nlab", targets[1].source_key
        )
    async with session_factory() as session:
        stale = await session.get(
            ExternalSourceProjectionStale, ("nlab", source.source_key)
        )
        assert stale is not None


async def test_adding_second_exact_candidate_invalidates_resolved_lookup(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    first_target = parse_nlab_document(
        "pages/first/content.md", "First.\n", title="Duplicate"
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            first_target, build_external_source_chunks(first_target)
        )
    async with session_factory() as session:
        catalog = await stored_reference_catalog(session)

    dependent = resolve_document_links(
        parse_nlab_document(
            "pages/source/content.md", "See [[Duplicate]].\n", title="Source"
        ),
        catalog,
    )
    assert dependent.link_occurrences[0].resolution_status == "resolved"
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            dependent, build_external_source_chunks(dependent)
        )

    second_target = parse_nlab_document(
        "pages/second/content.md", "Second.\n", title="Duplicate"
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            second_target, build_external_source_chunks(second_target)
        )

    async with session_factory() as session:
        stale = await session.get(
            ExternalSourceProjectionStale,
            ("nlab", dependent.source_key),
        )
    assert stale is not None


async def test_deleting_projection_stale_owner_retires_its_logical_work_key(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = resolve_document_links(
        parse_nlab_document(
            "pages/removed/content.md",
            "See [missing](https://en.wikipedia.org/wiki/Synthetic_missing_entry).\n",
            title="Removed",
        ),
        ExternalSourceReferenceCatalog(),
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            source, build_external_source_chunks(source)
        )
        target = wikipedia_article_to_document(
            "Synthetic_missing_entry", "Synthetic_missing_entry", "<p>Now admitted.</p>"
        )
        await ExternalSourceRepository(session).replace_document(
            target, build_external_source_chunks(target)
        )
    async with session_factory() as session, session.begin():
        stale = await session.get(
            ExternalSourceProjectionStale, ("nlab", source.source_key)
        )
        assert stale is not None
        await ExternalSourceRepository(session).delete_document(
            "nlab", source.source_key
        )
    async with session_factory() as session:
        assert (
            await session.get(
                ExternalSourceProjectionStale, ("nlab", source.source_key)
            )
            is None
        )
