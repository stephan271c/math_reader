from __future__ import annotations

from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.external_sources.background_sync import ExternalSourceSyncStateService
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.indexing import publish_external_source_projection_metadata
from app.external_sources.models import ExternalSourceSetting
from app.external_sources.parsing import parse_nlab_document
from app.external_sources.repository import ExternalSourceRepository
from app.settings.external_sources import ExternalSourceSettingsService


async def test_publication_mutex_precedes_source_lease_row_lock(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document = parse_nlab_document(
        "pages/ordered/content.md", "Ordered publication.\n", title="Ordered"
    )
    async with session_factory() as session:
        await ExternalSourceSettingsService(session).list()
        setting = await session.get(ExternalSourceSetting, "nlab")
        assert setting is not None
        lease_token = await ExternalSourceSyncStateService(session).acquire_lease(
            "nlab"
        )
        assert lease_token is not None
        await ExternalSourceRepository(session).replace_document(
            document, build_external_source_chunks(document)
        )
        await session.commit()
        preference_version = setting.preference_version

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
        await publish_external_source_projection_metadata(
            session_factory,
            document,
            source="nlab",
            lease_token=lease_token,
            preference_version=preference_version,
        )
    finally:
        event.remove(bind, "before_cursor_execute", record_statement)

    generation_lock = next(
        index
        for index, statement in enumerate(statements)
        if "from external_source_projection_generations" in statement
    )
    source_state_lock = next(
        index
        for index, statement in enumerate(statements)
        if "from external_source_sync_states" in statement
    )
    assert generation_lock < source_state_lock
