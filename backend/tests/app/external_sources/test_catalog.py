from __future__ import annotations

from sqlalchemy import delete, event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.external_sources.catalog import (
    reference_identity_projection,
    stored_reference_catalog,
)
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.models import (
    ExternalSourceCatalogIdentity,
    ExternalSource,
    ExternalSourceSyncState,
)
from app.external_sources.parsing import parse_nlab_document
from app.external_sources.repository import ExternalSourceRepository


async def test_catalog_reconstructs_only_unbackfilled_documents_then_goes_compact_only(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    legacy = parse_nlab_document(
        "pages/legacy/content.md",
        "!redirect [[Former name]]\n# Named section\nLegacy.\n",
        title="Legacy title",
    )
    compact = parse_nlab_document(
        "pages/compact/content.md",
        "# Compact section\nCompact.\n",
        title="Compact title",
    )
    async with session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        legacy_row = await repository.replace_document(
            legacy, build_external_source_chunks(legacy)
        )
        await repository.replace_document(
            compact, build_external_source_chunks(compact)
        )
        session.add(
            ExternalSourceSyncState(
                source="nlab",
                reconciliation_incomplete=True,
            )
        )
        await session.execute(
            delete(ExternalSourceCatalogIdentity).where(
                ExternalSourceCatalogIdentity.document_id == legacy_row.id
            )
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

    async with session_factory() as session:
        bind = session.get_bind()
        event.listen(bind, "before_cursor_execute", record_statement)
        try:
            catalog = await stored_reference_catalog(session)
        finally:
            event.remove(bind, "before_cursor_execute", record_statement)

    assert catalog.resolve("nlab", "Former name")[0] == "resolved"
    assert catalog.resolve("nlab", "Compact title")[0] == "resolved"
    assert set(reference_identity_projection(legacy)).issubset(
        set(catalog.identities())
    )
    document_queries = [
        statement
        for statement in statements
        if " from external_source_documents " in f" {statement} "
    ]
    assert len(document_queries) == 1
    assert "not (exists" in document_queries[0]
    assert sum("external_source_sections" in statement for statement in statements) == 1
    assert (
        sum("external_source_nlab_aliases" in statement for statement in statements)
        == 1
    )

    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).refresh_projection_metadata(legacy)
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None
        state.reconciliation_incomplete = False

    statements.clear()
    async with session_factory() as session:
        bind = session.get_bind()
        event.listen(bind, "before_cursor_execute", record_statement)
        try:
            compact_catalog = await stored_reference_catalog(session)
        finally:
            event.remove(bind, "before_cursor_execute", record_statement)

    assert compact_catalog.resolve("nlab", "Former name")[0] == "resolved"
    assert not any(
        table in statement
        for statement in statements
        for table in (
            "external_source_documents",
            "external_source_sections",
            "external_source_nlab_aliases",
        )
    )


async def test_catalog_exclusion_skips_legacy_hydration_for_excluded_source(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document = parse_nlab_document(
        "pages/legacy/content.md",
        "Legacy.\n",
        title="Legacy title",
    )
    async with session_factory() as session, session.begin():
        stored = await ExternalSourceRepository(session).replace_document(
            document, build_external_source_chunks(document)
        )
        session.add(
            ExternalSourceSyncState(source="nlab", reconciliation_incomplete=True)
        )
        await session.execute(
            delete(ExternalSourceCatalogIdentity).where(
                ExternalSourceCatalogIdentity.document_id == stored.id
            )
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
        statements.append(statement.casefold())

    async with session_factory() as session:
        bind = session.get_bind()
        event.listen(bind, "before_cursor_execute", record_statement)
        try:
            catalog = await stored_reference_catalog(
                session, exclude_source=ExternalSource.NLAB
            )
        finally:
            event.remove(bind, "before_cursor_execute", record_statement)

    assert catalog.resolve("nlab", "Legacy title")[0] == "unresolved"
    assert not any("external_source_documents" in value for value in statements)
