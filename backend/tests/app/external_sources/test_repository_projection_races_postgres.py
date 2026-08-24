from __future__ import annotations

import asyncio
from contextlib import suppress

import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.external_sources.catalog import stored_reference_catalog
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.models import ExternalSourceProjectionStale
from app.external_sources.parsing import parse_nlab_document
from app.external_sources.references import resolve_document_links
from app.external_sources.repository import ExternalSourceRepository
from app.external_sources.wikipedia_sync import wikipedia_article_to_document
from tests.postgres_support import PostgresTestDatabase


@pytest.mark.postgres_concurrency
@pytest.mark.parametrize(
    ("dependent_operation", "target_operation"),
    (
        ("replace", "replace"),
        ("refresh", "replace"),
        ("replace", "delete"),
    ),
)
async def test_projection_publication_mutex_closes_dependency_discovery_races(
    postgres_database: PostgresTestDatabase,
    dependent_operation: str,
    target_operation: str,
) -> None:
    session_factory = async_sessionmaker(
        postgres_database.engine,
        expire_on_commit=False,
    )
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
    assert dependent.resolution_dependencies
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            dependent, build_external_source_chunks(dependent)
        )

    mutation_flushed = asyncio.Event()
    release_dependent = asyncio.Event()
    lock_attempted = asyncio.Event()
    event_loop = asyncio.get_running_loop()
    dependent_session = session_factory()
    original_flush = dependent_session.flush
    pause_next_flush = True

    async def flush_with_barrier(objects: object = None) -> None:
        nonlocal pause_next_flush
        await original_flush(objects)  # type: ignore[arg-type]
        if pause_next_flush:
            pause_next_flush = False
            mutation_flushed.set()
            await release_dependent.wait()

    def record_publication_lock(
        _connection: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: bool,
    ) -> None:
        normalized = " ".join(statement.casefold().split())
        if (
            "from external_source_projection_generations" in normalized
            and "for update" in normalized
        ):
            event_loop.call_soon_threadsafe(lock_attempted.set)

    async def publish_target() -> None:
        async with session_factory() as session, session.begin():
            repository = ExternalSourceRepository(session)
            if target_operation == "delete":
                assert await repository.delete_document("wikipedia", "Synthetic_fixture_target")
            else:
                renamed = wikipedia_article_to_document(
                    "Synthetic_fixture_target", "Renamed target", "<p>Target text.</p>"
                )
                await repository.replace_document(
                    renamed, build_external_source_chunks(renamed)
                )

    dependent_task: asyncio.Task[object] | None = None
    target_task: asyncio.Task[None] | None = None
    bind = postgres_database.engine.sync_engine
    try:
        await dependent_session.begin()
        dependent_session.flush = flush_with_barrier  # type: ignore[method-assign]
        repository = ExternalSourceRepository(dependent_session)
        if dependent_operation == "refresh":
            dependent_task = asyncio.create_task(
                repository.refresh_projection_metadata(dependent)
            )
        else:
            dependent_task = asyncio.create_task(
                repository.replace_document(
                    dependent, build_external_source_chunks(dependent)
                )
            )
        await asyncio.wait_for(mutation_flushed.wait(), timeout=5)

        event.listen(bind, "before_cursor_execute", record_publication_lock)
        target_task = asyncio.create_task(publish_target())
        await asyncio.wait_for(lock_attempted.wait(), timeout=5)
        assert not target_task.done()

        release_dependent.set()
        await asyncio.wait_for(dependent_task, timeout=5)
        await dependent_session.commit()
        await asyncio.wait_for(target_task, timeout=5)
    finally:
        event.remove(bind, "before_cursor_execute", record_publication_lock)
        release_dependent.set()
        for task in (dependent_task, target_task):
            if task is not None and not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        if dependent_session.in_transaction():
            await dependent_session.rollback()
        await dependent_session.close()

    async with session_factory() as session:
        stale = await session.get(
            ExternalSourceProjectionStale,
            ("nlab", dependent.source_key),
        )
    assert stale is not None
