from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.external_sources.background_sync import ExternalSourceSyncStateService
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.indexing import external_source_index_fingerprint
from app.external_sources.models import (
    ExternalSource,
    ExternalSourceDocument,
    ExternalSourceProjectionStale,
    ExternalSourceSearchChunk,
    ExternalSourceSetting,
    ExternalSourceSyncState,
)
from app.external_sources.repository import ExternalSourceRepository
import app.external_sources.stored_projection as stored_projection_module
import app.external_sources.sync as sync_module
from app.external_sources.sync import (
    ExternalSourceSynchronizer,
    ExternalSourceUpdatePlan,
)
from app.external_sources.wikipedia_sync import wikipedia_article_to_document
from app.settings.external_sources import ExternalSourceSettingsService


class _EmbeddingRuntime:
    def __init__(self, dimensions: int, *, fail_on_call: int | None = None) -> None:
        self.dimensions = dimensions
        self.fail_on_call = fail_on_call
        self.calls = 0

    def embed_texts(self, texts: list[str], **_: object) -> list[list[float]]:
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("injected embedding failure")
        return [[1.0] * self.dimensions for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        del query
        return [1.0] * self.dimensions


async def _initialize_preferences(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        await ExternalSourceSettingsService(session).list()


async def _admit_nlab(
    session_factory: async_sessionmaker[AsyncSession],
) -> tuple[UUID, int]:
    async with session_factory() as session:
        setting = await session.get(ExternalSourceSetting, "nlab")
        assert setting is not None
        token = await ExternalSourceSyncStateService(session).acquire_lease("nlab")
        assert token is not None
        await session.commit()
        return token, setting.preference_version


class _StoredRepairWorkspace:
    def __init__(self, commit: str, pages: dict[str, str]) -> None:
        self.commit = commit
        self.pages = pages
        self.enumerations = 0
        self.reads: list[str] = []

    def prepare_checkpoint(
        self, previous_commit: str | None, *, rebuild: bool = False
    ) -> ExternalSourceUpdatePlan:
        return ExternalSourceUpdatePlan(
            source=ExternalSource.NLAB,
            previous_commit=previous_commit,
            current_commit=self.commit,
            changed_source_keys=(),
            rebuild=rebuild,
        )

    def enumerate(
        self, checkpoint: ExternalSourceUpdatePlan
    ) -> ExternalSourceUpdatePlan:
        self.enumerations += 1
        return ExternalSourceUpdatePlan(
            source=ExternalSource.NLAB,
            previous_commit=checkpoint.previous_commit,
            current_commit=checkpoint.current_commit,
            changed_source_keys=tuple(sorted(self.pages)),
            rebuild=checkpoint.rebuild,
        )

    def read_blob(self, commit: str, source_key: str) -> str:
        self.reads.append(source_key)
        assert commit == self.commit
        if source_key.endswith("/name"):
            return source_key.split("/")[-2]
        return self.pages[source_key]


@dataclass(frozen=True, slots=True)
class _StoredRepairSetup:
    settings: Settings
    workspace: _StoredRepairWorkspace
    commit: str
    dependent_id: UUID
    dependent_content_hash: str
    dependent_vectors: tuple[tuple[float, ...], ...]
    unrelated_id: UUID


async def _prepare_stored_repair_setup(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> _StoredRepairSetup:
    await _initialize_preferences(session_factory)
    settings = Settings(
        _env_file=None,
        pgvector_dimensions=1024,
        external_source_corpora_dir=tmp_path,
    )
    target = wikipedia_article_to_document(
        "Synthetic_fixture_target", "Target title", "<p>Target text.</p>"
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            target, build_external_source_chunks(target)
        )

    commit = "d" * 40
    pages = {
        "pages/dependent/content.md": (
            "See [target](https://en.wikipedia.org/wiki/Synthetic_fixture_target).\n"
        ),
        "pages/unrelated/content.md": "No references.\n",
    }
    workspace = _StoredRepairWorkspace(commit, pages)
    synchronizer = ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(1024),
    )
    monkeypatch.setattr(synchronizer, "_workspace", lambda _source: workspace)
    token, version = await _admit_nlab(session_factory)
    result = await synchronizer.synchronize_admitted(
        "nlab", lease_token=token, preference_version=version
    )
    assert result.changed_documents == 2
    assert workspace.enumerations == 1
    async with session_factory() as session:
        unrelated = await session.scalar(
            select(ExternalSourceDocument).where(
                ExternalSourceDocument.source_key == "pages/unrelated/content.md"
            )
        )
        assert unrelated is not None
        dependent = await session.scalar(
            select(ExternalSourceDocument)
            .where(ExternalSourceDocument.source_key == "pages/dependent/content.md")
            .options(selectinload(ExternalSourceDocument.chunks))
        )
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert dependent is not None
        assert state is not None and state.upstream_commit == commit
        return _StoredRepairSetup(
            settings=settings,
            workspace=workspace,
            commit=commit,
            dependent_id=dependent.id,
            dependent_content_hash=dependent.content_hash,
            dependent_vectors=tuple(
                tuple(chunk.embedding) for chunk in dependent.chunks
            ),
            unrelated_id=unrelated.id,
        )


async def test_stored_repair_exact_noop_settlement_preserves_projection(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = await _prepare_stored_repair_setup(session_factory, tmp_path, monkeypatch)
    setup.workspace.reads.clear()

    async with session_factory() as session, session.begin():
        session.add(
            ExternalSourceProjectionStale(
                owner_source="nlab",
                owner_source_key="pages/dependent/content.md",
                generation=1,
            )
        )
    monkeypatch.setattr(
        sync_module,
        "parse_external_source_file",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("stored dependency repair must not parse upstream")
        ),
    )
    progress: list[sync_module.ExternalSourceSyncProgress] = []
    valid_runtime = _EmbeddingRuntime(1024)
    synchronizer = ExternalSourceSynchronizer(
        session_factory,
        settings=setup.settings,
        embedding_runtime=valid_runtime,
        progress_reporter=progress.append,
    )
    monkeypatch.setattr(
        synchronizer,
        "_workspace",
        lambda _source: (_ for _ in ()).throw(
            AssertionError("stored dependency repair must not access Git")
        ),
    )
    token, version = await _admit_nlab(session_factory)
    valid = await synchronizer.synchronize_admitted(
        "nlab", lease_token=token, preference_version=version
    )
    assert valid.changed_documents == 1
    assert valid.parsed_documents == 0
    assert valid.vectors_reused == len(setup.dependent_vectors)
    assert valid.vectors_computed == 0
    assert valid_runtime.calls == 0
    assert setup.workspace.reads == []
    assert "repairing-stored-dependencies" in {item.stage for item in progress}
    async with session_factory() as session:
        dependent = await session.scalar(
            select(ExternalSourceDocument)
            .where(ExternalSourceDocument.source_key == "pages/dependent/content.md")
            .options(selectinload(ExternalSourceDocument.chunks))
        )
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert dependent is not None
        assert dependent.id == setup.dependent_id
        assert dependent.content_hash == setup.dependent_content_hash
        assert dependent.index_fingerprint == external_source_index_fingerprint(
            setup.settings
        )
        assert tuple(tuple(chunk.embedding) for chunk in dependent.chunks) == (
            setup.dependent_vectors
        )
        assert not list(await session.scalars(select(ExternalSourceProjectionStale)))
        assert state is not None
        assert state.upstream_commit == setup.commit
        assert state.next_run_at is not None
        assert state.next_run_at.replace(tzinfo=UTC) <= datetime.now(UTC)

    setup.workspace.reads.clear()
    no_change_runtime = _EmbeddingRuntime(1024)
    current_sync = ExternalSourceSynchronizer(
        session_factory,
        settings=setup.settings,
        embedding_runtime=no_change_runtime,
    )
    monkeypatch.setattr(current_sync, "_workspace", lambda _source: setup.workspace)
    token, version = await _admit_nlab(session_factory)
    current = await current_sync.synchronize_admitted(
        "nlab", lease_token=token, preference_version=version
    )
    assert current.was_current
    assert current.changed_documents == 0
    assert no_change_runtime.calls == 0
    assert setup.workspace.enumerations == 1
    assert setup.workspace.reads == []


async def test_stored_repair_discards_superseded_generation_before_publication(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = await _prepare_stored_repair_setup(session_factory, tmp_path, monkeypatch)
    renamed = wikipedia_article_to_document(
        "Synthetic_fixture_target", "Renamed target", "<p>Changed target text.</p>"
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            renamed, build_external_source_chunks(renamed)
        )

    original_publish = stored_projection_module.publish_stored_dependency_repair
    original_replace_projection = (
        ExternalSourceRepository.replace_document_resolution_projection
    )
    injected_newer_generation = False
    repair_writes = 0

    async def count_repair_write(self, *args, **kwargs):
        nonlocal repair_writes
        repair_writes += 1
        return await original_replace_projection(self, *args, **kwargs)

    async def publish_after_newer_invalidation(*args, **kwargs):
        nonlocal injected_newer_generation
        if not injected_newer_generation:
            injected_newer_generation = True
            newest = wikipedia_article_to_document(
                "Synthetic_fixture_target", "Newest target", "<p>Changed target text.</p>"
            )
            async with session_factory() as session, session.begin():
                await ExternalSourceRepository(session).replace_document(
                    newest, build_external_source_chunks(newest)
                )
        return await original_publish(*args, **kwargs)

    monkeypatch.setattr(
        ExternalSourceRepository,
        "replace_document_resolution_projection",
        count_repair_write,
    )
    monkeypatch.setattr(
        stored_projection_module,
        "publish_stored_dependency_repair",
        publish_after_newer_invalidation,
    )
    setup.workspace.reads.clear()
    runtime = _EmbeddingRuntime(1024)
    synchronizer = ExternalSourceSynchronizer(
        session_factory,
        settings=setup.settings,
        embedding_runtime=runtime,
    )
    monkeypatch.setattr(
        synchronizer,
        "_workspace",
        lambda _source: (_ for _ in ()).throw(
            AssertionError("stored dependency repair must not access Git")
        ),
    )
    token, version = await _admit_nlab(session_factory)
    result = await synchronizer.synchronize_admitted(
        "nlab", lease_token=token, preference_version=version
    )

    assert result.changed_documents == 1
    assert result.parsed_documents == 0
    assert result.vectors_computed == 1
    assert runtime.calls == 2
    assert repair_writes == 1
    assert injected_newer_generation
    assert setup.workspace.enumerations == 1
    assert setup.workspace.reads == []
    async with session_factory() as session:
        dependent = await session.scalar(
            select(ExternalSourceDocument)
            .where(ExternalSourceDocument.source_key == "pages/dependent/content.md")
            .options(selectinload(ExternalSourceDocument.chunks))
        )
        unrelated = await session.scalar(
            select(ExternalSourceDocument).where(
                ExternalSourceDocument.source_key == "pages/unrelated/content.md"
            )
        )
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert dependent is not None and unrelated is not None
        assert dependent.id == setup.dependent_id
        assert dependent.content_hash == setup.dependent_content_hash
        assert dependent.index_fingerprint == external_source_index_fingerprint(
            setup.settings
        )
        assert dependent.chunks
        assert "reference: Newest target" in dependent.chunks[0].model_text
        assert all(len(chunk.embedding) == 1024 for chunk in dependent.chunks)
        assert unrelated.id == setup.unrelated_id
        assert not list(await session.scalars(select(ExternalSourceProjectionStale)))
        assert state is not None and state.upstream_commit == setup.commit


async def test_stored_repair_failure_retains_stale_generation_and_checkpoint(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = await _prepare_stored_repair_setup(session_factory, tmp_path, monkeypatch)
    interrupted = wikipedia_article_to_document(
        "Synthetic_fixture_target", "Interrupted target", "<p>Changed target text.</p>"
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            interrupted, build_external_source_chunks(interrupted)
        )
    async with session_factory() as session:
        [admitted_stale] = list(
            await session.scalars(select(ExternalSourceProjectionStale))
        )
        admitted_generation = admitted_stale.generation

    failing = ExternalSourceSynchronizer(
        session_factory,
        settings=setup.settings,
        embedding_runtime=_EmbeddingRuntime(1024, fail_on_call=1),
    )
    monkeypatch.setattr(
        failing,
        "_workspace",
        lambda _source: (_ for _ in ()).throw(
            AssertionError("stored dependency repair must not access Git")
        ),
    )
    token, version = await _admit_nlab(session_factory)
    with pytest.raises(RuntimeError, match="injected embedding failure"):
        await failing.synchronize_admitted(
            "nlab", lease_token=token, preference_version=version
        )

    async with session_factory() as session:
        [remaining_stale] = list(
            await session.scalars(select(ExternalSourceProjectionStale))
        )
        dependent = await session.scalar(
            select(ExternalSourceDocument)
            .where(ExternalSourceDocument.source_key == "pages/dependent/content.md")
            .options(selectinload(ExternalSourceDocument.chunks))
        )
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert remaining_stale.generation == admitted_generation
        assert dependent is not None
        assert dependent.index_fingerprint == external_source_index_fingerprint(
            setup.settings
        )
        assert tuple(tuple(chunk.embedding) for chunk in dependent.chunks) == (
            setup.dependent_vectors
        )
        assert all(
            "reference: Interrupted target" not in chunk.model_text
            for chunk in dependent.chunks
        )
        assert state is not None and state.upstream_commit == setup.commit

    runtime = _EmbeddingRuntime(1024)
    retry = ExternalSourceSynchronizer(
        session_factory,
        settings=setup.settings,
        embedding_runtime=runtime,
    )
    monkeypatch.setattr(
        retry,
        "_workspace",
        lambda _source: (_ for _ in ()).throw(
            AssertionError("stored dependency repair must not access Git")
        ),
    )
    token, version = await _admit_nlab(session_factory)
    resumed = await retry.synchronize_admitted(
        "nlab", lease_token=token, preference_version=version
    )
    assert resumed.changed_documents == 1
    assert runtime.calls == 1
    async with session_factory() as session:
        dependent = await session.scalar(
            select(ExternalSourceDocument)
            .where(ExternalSourceDocument.source_key == "pages/dependent/content.md")
            .options(selectinload(ExternalSourceDocument.chunks))
        )
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert dependent is not None and dependent.chunks
        assert "reference: Interrupted target" in dependent.chunks[0].model_text
        assert dependent.index_fingerprint == external_source_index_fingerprint(
            setup.settings
        )
        assert all(len(chunk.embedding) == 1024 for chunk in dependent.chunks)
        assert not list(await session.scalars(select(ExternalSourceProjectionStale)))
        assert state is not None and state.upstream_commit == setup.commit


async def test_stored_repair_retry_converges_to_exact_newest_generation(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = await _prepare_stored_repair_setup(session_factory, tmp_path, monkeypatch)
    intermediate = wikipedia_article_to_document(
        "Synthetic_fixture_target", "Intermediate target", "<p>Changed target text.</p>"
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            intermediate, build_external_source_chunks(intermediate)
        )
    async with session_factory() as session:
        [first_stale] = list(
            await session.scalars(select(ExternalSourceProjectionStale))
        )
        first_generation = first_stale.generation

    failing = ExternalSourceSynchronizer(
        session_factory,
        settings=setup.settings,
        embedding_runtime=_EmbeddingRuntime(1024, fail_on_call=1),
    )
    monkeypatch.setattr(
        failing,
        "_workspace",
        lambda _source: (_ for _ in ()).throw(
            AssertionError("stored dependency repair must not access Git")
        ),
    )
    token, version = await _admit_nlab(session_factory)
    with pytest.raises(RuntimeError, match="injected embedding failure"):
        await failing.synchronize_admitted(
            "nlab", lease_token=token, preference_version=version
        )

    newest = wikipedia_article_to_document(
        "Synthetic_fixture_target", "Newest retry target", "<p>Changed target text.</p>"
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            newest, build_external_source_chunks(newest)
        )
    async with session_factory() as session:
        [newest_stale] = list(
            await session.scalars(select(ExternalSourceProjectionStale))
        )
        assert newest_stale.generation > first_generation

    runtime = _EmbeddingRuntime(1024)
    retry = ExternalSourceSynchronizer(
        session_factory,
        settings=setup.settings,
        embedding_runtime=runtime,
    )
    monkeypatch.setattr(
        retry,
        "_workspace",
        lambda _source: (_ for _ in ()).throw(
            AssertionError("stored dependency repair must not access Git")
        ),
    )
    token, version = await _admit_nlab(session_factory)
    result = await retry.synchronize_admitted(
        "nlab", lease_token=token, preference_version=version
    )

    assert result.changed_documents == 1
    assert result.parsed_documents == 0
    assert runtime.calls == 1
    async with session_factory() as session:
        dependent = await session.scalar(
            select(ExternalSourceDocument)
            .where(ExternalSourceDocument.source_key == "pages/dependent/content.md")
            .options(selectinload(ExternalSourceDocument.chunks))
        )
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert dependent is not None and dependent.chunks
        assert dependent.id == setup.dependent_id
        assert dependent.content_hash == setup.dependent_content_hash
        assert dependent.index_fingerprint == external_source_index_fingerprint(
            setup.settings
        )
        assert "reference: Newest retry target" in dependent.chunks[0].model_text
        assert all(
            "reference: Intermediate target" not in chunk.model_text
            for chunk in dependent.chunks
        )
        assert all(len(chunk.embedding) == 1024 for chunk in dependent.chunks)
        assert not list(await session.scalars(select(ExternalSourceProjectionStale)))
        assert state is not None and state.upstream_commit == setup.commit


async def test_malformed_stored_chunks_fall_back_to_exact_source_repair(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = await _prepare_stored_repair_setup(session_factory, tmp_path, monkeypatch)
    renamed = wikipedia_article_to_document(
        "Synthetic_fixture_target", "Compatibility fallback target", "<p>Target text.</p>"
    )
    async with session_factory() as session, session.begin():
        await session.execute(
            delete(ExternalSourceSearchChunk).where(
                ExternalSourceSearchChunk.document_id == setup.dependent_id
            )
        )
        await ExternalSourceRepository(session).replace_document(
            renamed, build_external_source_chunks(renamed)
        )

    setup.workspace.reads.clear()
    runtime = _EmbeddingRuntime(1024)
    synchronizer = ExternalSourceSynchronizer(
        session_factory,
        settings=setup.settings,
        embedding_runtime=runtime,
    )
    monkeypatch.setattr(synchronizer, "_workspace", lambda _source: setup.workspace)
    token, version = await _admit_nlab(session_factory)
    repaired = await synchronizer.synchronize_admitted(
        "nlab", lease_token=token, preference_version=version
    )

    assert repaired.changed_documents == 1
    assert repaired.parsed_documents == 1
    assert repaired.vectors_computed == 1
    assert runtime.calls == 1
    assert setup.workspace.enumerations == 1
    assert "pages/dependent/content.md" in setup.workspace.reads
    async with session_factory() as session:
        dependent = await session.scalar(
            select(ExternalSourceDocument)
            .where(ExternalSourceDocument.source_key == "pages/dependent/content.md")
            .options(selectinload(ExternalSourceDocument.chunks))
        )
        unrelated = await session.scalar(
            select(ExternalSourceDocument).where(
                ExternalSourceDocument.source_key == "pages/unrelated/content.md"
            )
        )
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert dependent is not None and unrelated is not None
        assert dependent.id == setup.dependent_id
        assert dependent.content_hash == setup.dependent_content_hash
        assert dependent.index_fingerprint == external_source_index_fingerprint(
            setup.settings
        )
        assert dependent.chunks
        assert "reference: Compatibility fallback target" in (
            dependent.chunks[0].model_text
        )
        assert all(len(chunk.embedding) == 1024 for chunk in dependent.chunks)
        assert unrelated.id == setup.unrelated_id
        assert not list(await session.scalars(select(ExternalSourceProjectionStale)))
        assert state is not None and state.upstream_commit == setup.commit
