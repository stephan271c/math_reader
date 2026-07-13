from __future__ import annotations

import asyncio
import os
from uuid import uuid4

import pytest
from sqlalchemy import delete, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    async_sessionmaker,
    create_async_engine,
)

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.types import PdfChatContextBaseline
from app.chat.models import ChatThread
from app.chat.repository import ChatRepository
from app.projects.models import Project

_DEFAULT_POSTGRES_TEST_DATABASE_URL = (
    "postgresql+asyncpg://postgres:postgres@localhost:5433/math_reader"
)


def _empty_baseline() -> PdfChatContextBaseline:
    return PdfChatContextBaseline(
        schema_version=1,
        project_documents={
            "total_count": 0,
            "rendered_count": 0,
            "truncated": False,
            "items": [],
        },
        project_document_snapshots=(),
        initial_current_pdf_name="Admission.pdf",
        initial_current_pdf_document_id="admission-document",
        initial_current_pdf_page=None,
    )


async def test_postgres_workspace_and_admission_metadata_writers_serialize() -> None:
    engine = await _postgres_engine_or_skip()
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    project_id = uuid4()
    thread_id = uuid4()
    workspace_locked = asyncio.Event()
    release_workspace = asyncio.Event()
    admission_attempted = asyncio.Event()

    try:
        async with session_factory() as session:
            session.add(Project(id=project_id, name=f"metadata-race-{project_id}"))
            session.add(
                ChatThread(
                    id=thread_id,
                    project_id=project_id,
                    title="Metadata race",
                    metadata_json={"retained": {"unrelated": True}},
                )
            )
            await session.commit()

        async with (
            session_factory() as admission_session,
            session_factory() as workspace_session,
        ):
            admission_repository = ChatRepository(admission_session)
            stale_thread = await admission_repository.get_thread_basic(thread_id)
            assert stale_thread is not None
            assert "thread_workspace_state" not in (stale_thread.metadata_json or {})

            async def write_workspace() -> None:
                await ChatRepository(workspace_session).update_thread_workspace_state(
                    thread_id,
                    open_document_ids=[],
                    active_document_id=None,
                    page_by_document_id={},
                )
                workspace_locked.set()
                await release_workspace.wait()
                await workspace_session.commit()

            async def write_admission() -> None:
                admission_attempted.set()
                serialized = await admission_repository.lock_thread_metadata(thread_id)
                assert serialized.thread is stale_thread
                admission_repository.set_thread_current_pdf_state_if_changed(
                    serialized,
                    current_pdf=CurrentPdfContext(
                        name="Admission.pdf",
                        document_id="admission-document",
                    ),
                )
                admission_repository.set_thread_context_baseline(
                    serialized,
                    baseline=_empty_baseline(),
                )
                await admission_session.commit()

            workspace_task = asyncio.create_task(write_workspace())
            await asyncio.wait_for(workspace_locked.wait(), timeout=2)
            admission_task = asyncio.create_task(write_admission())
            await asyncio.wait_for(admission_attempted.wait(), timeout=2)
            assert not admission_task.done()

            release_workspace.set()
            await asyncio.gather(workspace_task, admission_task)

        async with session_factory() as session:
            persisted = await session.get(ChatThread, thread_id)
        assert persisted is not None
        assert persisted.metadata_json is not None
        assert persisted.metadata_json["retained"] == {"unrelated": True}
        assert persisted.metadata_json["thread_workspace_state"] == {
            "schema_version": 1,
            "open_document_ids": [],
            "active_document_id": None,
            "page_by_document_id": {},
        }
        assert persisted.metadata_json["current_pdf_state"] == {
            "name": "Admission.pdf",
            "document_id": "admission-document",
            "page": None,
        }
        assert persisted.metadata_json["context_baseline"] == (
            _empty_baseline().to_metadata()
        )
    finally:
        release_workspace.set()
        async with session_factory() as session:
            await session.execute(delete(Project).where(Project.id == project_id))
            await session.commit()
        await engine.dispose()


async def _postgres_engine_or_skip() -> AsyncEngine:
    database_url = os.environ.get(
        "POSTGRES_TEST_DATABASE_URL",
        _DEFAULT_POSTGRES_TEST_DATABASE_URL,
    )
    engine = create_async_engine(database_url, connect_args={"timeout": 1})
    try:
        async with asyncio.timeout(2):
            async with engine.connect() as connection:
                tables = (
                    await connection.execute(
                        text(
                            "SELECT to_regclass('projects'), "
                            "to_regclass('chat_threads')"
                        )
                    )
                ).one()
                if tables[0] is None or tables[1] is None:
                    raise RuntimeError(
                        "Postgres is reachable but the app schema is not migrated."
                    )
    except Exception as exc:  # noqa: BLE001
        await engine.dispose()
        pytest.skip(f"Postgres chat concurrency database is unavailable: {exc}")
    return engine
