from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.config import EXTERNAL_SOURCE_QUEUE_NAME
from app.external_sources.background_sync import (
    DEFAULT_LEASE_DURATION,
    ExternalSourceLeaseLostError,
    ExternalSourcePreferenceChanged,
    ExternalSourceSyncStateService,
    dispatch_due_external_sources,
    require_current_preference,
)
from app.external_sources.models import (
    ExternalSourceDocument,
    ExternalSource,
    ExternalSourcePreferenceSource,
    ExternalSourceSetting,
    ExternalSourceSyncState,
)
from app.external_sources.indexing import external_source_content_hash
from app.external_sources.indexing import (
    EXTERNAL_SOURCE_CHUNKER_VERSION,
    EXTERNAL_SOURCE_PARSER_VERSION,
    ExternalSourceIndexState,
    external_source_embedding_fingerprint,
    external_source_index_state_is_fresh,
)
import app.external_sources.sync as sync_module
from app.external_sources.sync import (
    ExternalSourceSynchronizer,
    ExternalSourceSyncResult,
    ExternalSourceUpdatePlan,
)
from app.settings.external_sources import ExternalSourceSettingsService
from app.external_sources.task_names import (
    EXTERNAL_SOURCE_DISPATCH_TASK_NAME,
    EXTERNAL_SOURCE_SYNC_TASK_NAME,
)


class _Publisher:
    def __init__(self) -> None:
        self.calls: list[tuple[str, UUID, int]] = []

    def publish(self, source: str, lease_token: UUID, preference_version: int) -> None:
        self.calls.append((source, lease_token, preference_version))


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


class _Workspace:
    commit = "b" * 40

    def prepare(
        self, previous_commit: str | None, *, rebuild: bool = False
    ) -> ExternalSourceUpdatePlan:
        return ExternalSourceUpdatePlan(
            source=ExternalSource.NLAB,
            previous_commit=previous_commit,
            current_commit=self.commit,
            changed_source_keys=(
                "pages/1/content.md",
                "pages/2/content.md",
            ),
            rebuild=rebuild,
        )

    def read_blob(self, commit: str, source_key: str) -> str:
        assert commit == self.commit
        if source_key.endswith("/name"):
            return "First" if "/1/" in source_key else "Second"
        return "# Page\n\nA complete indexed page."


class _SnapshotWorkspace:
    def __init__(self, commit: str, pages: dict[str, str]) -> None:
        self.commit = commit
        self.pages = pages

    def prepare(
        self, previous_commit: str | None, *, rebuild: bool = False
    ) -> ExternalSourceUpdatePlan:
        return ExternalSourceUpdatePlan(
            source=ExternalSource.NLAB,
            previous_commit=previous_commit,
            current_commit=self.commit,
            changed_source_keys=tuple(sorted(self.pages)),
            rebuild=rebuild,
        )

    def read_blob(self, commit: str, source_key: str) -> str:
        assert commit == self.commit
        if source_key.endswith("/name"):
            return source_key.split("/")[-2]
        return self.pages[source_key]


def test_celery_routes_and_periodic_dispatch_use_the_dedicated_queue() -> None:
    from app.celery_app import celery_app

    assert celery_app.conf.task_routes[EXTERNAL_SOURCE_DISPATCH_TASK_NAME] == {
        "queue": EXTERNAL_SOURCE_QUEUE_NAME
    }
    assert celery_app.conf.task_routes[EXTERNAL_SOURCE_SYNC_TASK_NAME] == {
        "queue": EXTERNAL_SOURCE_QUEUE_NAME
    }
    schedule = celery_app.conf.beat_schedule["dispatch-due-external-sources"]
    assert schedule["task"] == EXTERNAL_SOURCE_DISPATCH_TASK_NAME
    assert 15 * 60 <= schedule["schedule"] <= 60 * 60


def test_projection_hash_covers_title_and_parser_metadata() -> None:
    raw = "unchanged source"
    baseline = external_source_content_hash(raw, title="Old")
    assert external_source_content_hash(raw, title="New") != baseline
    assert (
        external_source_content_hash(
            raw,
            title="Old",
            parser_inputs={"lemma": "Z1AB"},
        )
        != baseline
    )


def test_intentionally_empty_search_document_can_be_fresh() -> None:
    state = ExternalSourceIndexState(
        content_hash="omitted-content",
        upstream_revision=None,
        parser_version=EXTERNAL_SOURCE_PARSER_VERSION,
        chunker_version=EXTERNAL_SOURCE_CHUNKER_VERSION,
        embedding_fingerprint="current-embedding",
        has_chunks=False,
        embeddings_complete=True,
    )

    assert not external_source_index_state_is_fresh(
        state,
        content_hash="omitted-content",
        upstream_revision=None,
        embedding_fingerprint="current-embedding",
    )
    assert external_source_index_state_is_fresh(
        state,
        content_hash="omitted-content",
        upstream_revision=None,
        embedding_fingerprint="current-embedding",
        allow_empty=True,
    )


@pytest.mark.parametrize(
    ("setting_name", "replacement"),
    [
        ("external_source_chunk_soft_min_chars", 601),
        ("external_source_chunk_soft_max_chars", 9_999),
        ("embedding_model_name", "replacement-model"),
        ("pgvector_dimensions", 3),
    ],
)
def test_indexing_fingerprint_covers_every_effective_indexing_input(
    setting_name: str,
    replacement: object,
) -> None:
    settings = Settings(_env_file=None)
    changed = settings.model_copy(update={setting_name: replacement})

    assert external_source_embedding_fingerprint(changed) != (
        external_source_embedding_fingerprint(settings)
    )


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


async def test_lease_exclusivity_expiry_heartbeat_and_retry_schedule(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    async with session_factory() as session:
        service = ExternalSourceSyncStateService(session)
        first = await service.acquire_lease(
            "nlab", now=start, lease_duration=timedelta(minutes=10)
        )
        assert first is not None
        assert (
            await service.acquire_lease("nlab", now=start + timedelta(minutes=5))
            is None
        )
        second = await service.acquire_lease(
            "nlab",
            now=start + timedelta(minutes=11),
            lease_duration=timedelta(minutes=10),
        )
        assert second is not None and second != first
        execution = await service.claim_admission(
            "nlab",
            second,
            now=start + timedelta(minutes=11),
            lease_duration=timedelta(minutes=10),
        )
        with pytest.raises(ExternalSourceLeaseLostError):
            await service.claim_admission(
                "nlab", second, now=start + timedelta(minutes=11)
            )
        await service.heartbeat(
            "nlab",
            execution,
            now=start + timedelta(minutes=12),
            lease_duration=timedelta(hours=1),
        )
        assert (
            await service.acquire_lease("nlab", now=start + timedelta(minutes=40))
            is None
        )
        await service.record_failure(
            "nlab", execution, "sync_failed", now=start + timedelta(minutes=13)
        )
        await session.commit()

    async with session_factory() as session:
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None
        assert state.upstream_commit is None
        assert state.status == "failed"
        assert state.last_error_code == "sync_failed"
        assert state.next_run_at is not None
        assert state.next_run_at.replace(tzinfo=UTC) == start + timedelta(
            hours=6, minutes=13
        )
        assert state.lease_token is None


async def test_default_lease_survives_blocking_task_phase_and_recovers_after_expiry(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    blocking_phase = timedelta(hours=3)
    assert blocking_phase < timedelta(
        seconds=Settings(_env_file=None).external_source_task_time_limit_seconds
    )

    async with session_factory() as session:
        service = ExternalSourceSyncStateService(session)
        token = await service.acquire_lease("nlab", now=start)
        assert token is not None
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None and state.lease_expires_at is not None
        acquired_expiry = state.lease_expires_at.replace(tzinfo=UTC)
        assert acquired_expiry == start + DEFAULT_LEASE_DURATION

        after_blocking = start + blocking_phase
        assert await service.acquire_lease("nlab", now=after_blocking) is None
        await service.heartbeat("nlab", token, now=after_blocking)
        assert state.lease_expires_at is not None
        heartbeat_expiry = state.lease_expires_at.replace(tzinfo=UTC)
        assert heartbeat_expiry == after_blocking + DEFAULT_LEASE_DURATION
        assert heartbeat_expiry > acquired_expiry
        assert (
            await service.acquire_lease(
                "nlab", now=start + timedelta(hours=6, minutes=59)
            )
            is None
        )

        recovered = await service.acquire_lease(
            "nlab", now=heartbeat_expiry + timedelta(seconds=1)
        )
        assert recovered is not None and recovered != token


async def test_dispatch_skips_disabled_sources_and_old_version_cannot_resume(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await _initialize_preferences(session_factory)
    async with session_factory() as session:
        service = ExternalSourceSettingsService(session)
        for source in (
            ExternalSourcePreferenceSource.NLAB,
            ExternalSourcePreferenceSource.STACKS,
            ExternalSourcePreferenceSource.WIKIPEDIA,
        ):
            await service.update(source, enabled=False)

    publisher = _Publisher()
    assert await dispatch_due_external_sources(session_factory, publisher) == ()
    assert publisher.calls == []

    async with session_factory() as session:
        setting = await ExternalSourceSettingsService(session).update(
            ExternalSourcePreferenceSource.NLAB, enabled=True
        )
        old_version = setting.preference_version
    admissions = await dispatch_due_external_sources(session_factory, publisher)
    assert [item.source for item in admissions] == ["nlab"]
    old_token = admissions[0].lease_token

    async with session_factory() as session:
        service = ExternalSourceSettingsService(session)
        await service.update(ExternalSourcePreferenceSource.NLAB, enabled=False)
        await service.update(ExternalSourcePreferenceSource.NLAB, enabled=True)
    synchronizer = ExternalSourceSynchronizer(
        session_factory,
        settings=Settings(_env_file=None),
        embedding_runtime=_EmbeddingRuntime(1024),
    )
    with pytest.raises(ExternalSourcePreferenceChanged):
        await synchronizer._record_success(
            ExternalSource.NLAB,
            old_token,
            "c" * 40,
            preference_version=old_version,
        )
    async with session_factory() as session:
        with pytest.raises(ExternalSourcePreferenceChanged):
            await require_current_preference(session, "nlab", old_version)
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None and state.upstream_commit is None
        await ExternalSourceSyncStateService(session).record_stopped(
            "nlab", old_token, "preference_changed"
        )
        await session.commit()

    new_admissions = await dispatch_due_external_sources(session_factory, publisher)
    assert len(new_admissions) == 1
    assert new_admissions[0].preference_version > old_version
    assert new_admissions[0].lease_token != old_token


async def test_document_publications_survive_failure_and_retry_skips_fresh_work(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _initialize_preferences(session_factory)
    settings = Settings(
        _env_file=None,
        database_url="sqlite+aiosqlite:///unused",
        pgvector_dimensions=3,
        embedding_batch_size=32,
        external_source_corpora_dir=tmp_path,
    )
    failing_runtime = _EmbeddingRuntime(3, fail_on_call=2)
    synchronizer = ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=failing_runtime,
    )
    monkeypatch.setattr(synchronizer, "_workspace", lambda _source: _Workspace())
    token, version = await _admit_nlab(session_factory)

    with pytest.raises(RuntimeError, match="injected embedding failure"):
        await synchronizer.synchronize_admitted(
            "nlab", lease_token=token, preference_version=version
        )

    async with session_factory() as session:
        documents = list(
            await session.scalars(
                select(ExternalSourceDocument).order_by(
                    ExternalSourceDocument.source_key
                )
            )
        )
        assert [document.source_key for document in documents] == ["pages/1/content.md"]
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None
        assert state.upstream_commit is None
        assert state.last_error_code == "sync_failed"

    retry_runtime = _EmbeddingRuntime(3)
    retry = ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=retry_runtime,
    )
    monkeypatch.setattr(retry, "_workspace", lambda _source: _Workspace())
    retry_token, retry_version = await _admit_nlab(session_factory)
    result = await retry.synchronize_admitted(
        "nlab", lease_token=retry_token, preference_version=retry_version
    )

    assert result.changed_documents == 1
    assert retry_runtime.calls == 1
    async with session_factory() as session:
        assert len(list(await session.scalars(select(ExternalSourceDocument)))) == 2
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None
        assert state.upstream_commit == _Workspace.commit
        assert state.status == "idle"
        assert state.last_error_code is None

    changed_runtime = _EmbeddingRuntime(3)
    changed_model = ExternalSourceSynchronizer(
        session_factory,
        settings=settings.model_copy(
            update={"embedding_model_name": "replacement-embedding-model"}
        ),
        embedding_runtime=changed_runtime,
    )
    monkeypatch.setattr(changed_model, "_workspace", lambda _source: _Workspace())
    changed_token, changed_version = await _admit_nlab(session_factory)
    changed_result = await changed_model.synchronize_admitted(
        "nlab",
        lease_token=changed_token,
        preference_version=changed_version,
    )
    assert changed_result.changed_documents == 2
    assert changed_runtime.calls == 2


@pytest.mark.parametrize(
    ("setting_name", "replacement"),
    [
        ("external_source_chunk_soft_min_chars", 601),
        ("external_source_chunk_soft_max_chars", 9_999),
    ],
)
async def test_chunk_bound_change_republishes_git_documents_exactly_once(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setting_name: str,
    replacement: int,
) -> None:
    await _initialize_preferences(session_factory)
    settings = Settings(
        _env_file=None,
        database_url="sqlite+aiosqlite:///unused",
        pgvector_dimensions=3,
        external_source_corpora_dir=tmp_path,
    )

    async def synchronize_once(
        current_settings: Settings, runtime: _EmbeddingRuntime
    ) -> ExternalSourceSyncResult:
        synchronizer = ExternalSourceSynchronizer(
            session_factory,
            settings=current_settings,
            embedding_runtime=runtime,
        )
        monkeypatch.setattr(synchronizer, "_workspace", lambda _source: _Workspace())
        token, version = await _admit_nlab(session_factory)
        return await synchronizer.synchronize_admitted(
            "nlab", lease_token=token, preference_version=version
        )

    baseline_runtime = _EmbeddingRuntime(3)
    baseline = await synchronize_once(settings, baseline_runtime)
    assert baseline.changed_documents == 2
    assert baseline_runtime.calls == 2

    changed_settings = settings.model_copy(update={setting_name: replacement})
    changed_runtime = _EmbeddingRuntime(3)
    changed = await synchronize_once(changed_settings, changed_runtime)
    assert changed.changed_documents == 2
    assert changed_runtime.calls == 2

    monkeypatch.setattr(
        sync_module,
        "parse_external_source_file",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("fresh documents must not be parsed")
        ),
    )
    monkeypatch.setattr(
        sync_module,
        "build_external_source_chunks",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("fresh documents must not be chunked")
        ),
    )
    retry_runtime = _EmbeddingRuntime(3)
    retry = await synchronize_once(changed_settings, retry_runtime)
    assert retry.changed_documents == 0
    assert retry_runtime.calls == 0


async def test_full_manifest_reconciliation_restores_content_after_partial_run(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _initialize_preferences(session_factory)
    settings = Settings(
        _env_file=None,
        pgvector_dimensions=3,
        external_source_corpora_dir=tmp_path,
    )
    source_key = "pages/restored/content.md"

    async def run_snapshot(
        workspace: _SnapshotWorkspace, runtime: _EmbeddingRuntime
    ) -> None:
        synchronizer = ExternalSourceSynchronizer(
            session_factory, settings=settings, embedding_runtime=runtime
        )
        monkeypatch.setattr(synchronizer, "_workspace", lambda _source: workspace)
        token, version = await _admit_nlab(session_factory)
        await synchronizer.synchronize_admitted(
            "nlab", lease_token=token, preference_version=version
        )

    await run_snapshot(
        _SnapshotWorkspace("a" * 40, {source_key: "# Restored\n\nOriginal."}),
        _EmbeddingRuntime(3),
    )

    failed_snapshot = _SnapshotWorkspace(
        "b" * 40,
        {"pages/new/content.md": "# New\n\nThis preparation fails."},
    )
    with pytest.raises(RuntimeError, match="injected embedding failure"):
        await run_snapshot(failed_snapshot, _EmbeddingRuntime(3, fail_on_call=1))
    async with session_factory() as session:
        assert (
            await session.scalar(
                select(ExternalSourceDocument).where(
                    ExternalSourceDocument.source_key == source_key
                )
            )
            is None
        )
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None and state.upstream_commit == "a" * 40

    await run_snapshot(
        _SnapshotWorkspace("c" * 40, {source_key: "# Restored\n\nOriginal."}),
        _EmbeddingRuntime(3),
    )
    async with session_factory() as session:
        restored = await session.scalar(
            select(ExternalSourceDocument).where(
                ExternalSourceDocument.source_key == source_key
            )
        )
        assert restored is not None
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None and state.upstream_commit == "c" * 40
