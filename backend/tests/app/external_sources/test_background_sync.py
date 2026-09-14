from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
import gc
from hashlib import sha1
from pathlib import Path
from typing import Any, cast
from uuid import UUID
import weakref

import pytest
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.core.config import CeleryWorkerRole, EXTERNAL_SOURCE_QUEUE_NAME, Settings
from app.external_sources.background_sync import (
    DEFAULT_LEASE_DURATION,
    QUEUED_REDELIVERY_INTERVAL,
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
    ExternalSourceProjectionStale,
    ExternalSourceSetting,
    ExternalSourceSearchChunk,
    ExternalSourceSyncState,
)
from app.external_sources.repository import ExternalSourceRepository
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.parsing import parse_nlab_document
from app.external_sources.indexing import external_source_content_hash
from app.external_sources.indexing import (
    ExternalSourceIndexState,
    external_source_index_fingerprint,
    external_source_index_state_is_fresh,
    external_source_pipeline_migration,
)
import app.external_sources.indexing as indexing_module
import app.external_sources.stored_projection as stored_projection_module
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

    async def publish(
        self, source: str, lease_token: UUID, preference_version: int
    ) -> None:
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

    def remote_head(self) -> str:
        return self.commit

    def prepare_checkpoint(
        self, previous_commit: str | None, *, rebuild: bool = False
    ) -> ExternalSourceUpdatePlan:
        return ExternalSourceUpdatePlan(
            source=ExternalSource.NLAB,
            previous_commit=previous_commit,
            current_commit=self.commit,
            changed_source_keys=(),
            # The fixture retains only its current tree; other bases need a full
            # reconciliation just as an unavailable Git diff base would.
            diff_base_available=previous_commit in (None, self.commit),
            rebuild=rebuild,
        )

    def enumerate(
        self, checkpoint: ExternalSourceUpdatePlan
    ) -> ExternalSourceUpdatePlan:
        return replace(
            checkpoint,
            changed_source_keys=(
                "pages/1/content.md",
                "pages/2/content.md",
            ),
        )

    def incremental(
        self, checkpoint: ExternalSourceUpdatePlan
    ) -> ExternalSourceUpdatePlan:
        assert checkpoint.previous_commit == self.commit
        return checkpoint

    def blob_id(self, commit: str, source_key: str) -> str:
        content = self.read_blob(commit, source_key).encode("utf-8")
        return sha1(f"blob {len(content)}\0".encode() + content).hexdigest()

    def read_blob(self, commit: str, source_key: str) -> str:
        assert commit == self.commit
        if source_key.endswith("/name"):
            return "First" if "/1/" in source_key else "Second"
        return "# Page\n\nA complete indexed page."


@pytest.mark.parametrize(
    "publication_mode",
    tuple(stored_projection_module._StoredPublicationMode),
)
async def test_stored_candidate_runner_releases_and_rereads_boundary(
    monkeypatch: pytest.MonkeyPatch,
    publication_mode: stored_projection_module._StoredPublicationMode,
) -> None:
    settings = Settings(
        _env_file=None,
        pgvector_dimensions=3,
        external_source_embedding_group_max_documents=1,
    )
    reads: list[str] = []
    flushed: list[tuple[str, ...]] = []
    boundary_document: weakref.ReferenceType[object] | None = None

    class TrackedDocument:
        def __init__(self, source_key: str) -> None:
            self.source_key = source_key

    async def read_candidate(
        source_key: str, _generation: int | None
    ) -> stored_projection_module._StoredCandidate:
        nonlocal boundary_document
        reads.append(source_key)
        parsed = parse_nlab_document(
            f"pages/{source_key}/content.md", f"{source_key}.\n"
        )
        [chunk] = build_external_source_chunks(parsed)
        document = TrackedDocument(source_key)
        candidate = stored_projection_module._StoredCandidate(
            preparation=indexing_module.ExternalSourceEmbeddingInput(
                document=cast(Any, document),
                chunks=(chunk,),
                index_fingerprint="test-index",
            ),
            expectation=indexing_module.ExternalSourcePublicationExpectation(
                document_id=None
            ),
        )
        if source_key == "b" and reads.count("b") == 1:
            boundary_document = weakref.ref(document)
        return candidate

    async def prepare_and_publish(
        _session_factory: async_sessionmaker[AsyncSession],
        *,
        candidates: tuple[stored_projection_module._StoredCandidate, ...],
        **_kwargs: object,
    ) -> stored_projection_module.StoredProjectionRunResult:
        keys = tuple(item.preparation.document.source_key for item in candidates)
        flushed.append(keys)
        if keys == ("a",):
            gc.collect()
            assert boundary_document is not None
            assert boundary_document() is None
        return stored_projection_module.StoredProjectionRunResult(
            changed_documents=len(candidates),
            completed_documents=len(candidates),
        )

    async def heartbeat() -> None:
        return None

    monkeypatch.setattr(
        stored_projection_module,
        "_prepare_and_publish_group",
        prepare_and_publish,
    )
    result = await stored_projection_module._run_stored_candidates(
        cast(async_sessionmaker[AsyncSession], None),
        source=ExternalSource.NLAB,
        candidate_keys=(("a", None), ("b", None)),
        read_candidate=read_candidate,
        settings=settings,
        embedding_runtime=cast(Any, None),
        lease_token=UUID(int=1),
        preference_version=1,
        heartbeat=heartbeat,
        publication_mode=publication_mode,
        report_over_target=None,
    )

    assert reads == ["a", "b", "b"]
    assert flushed == [("a",), ("b",)]
    assert result.changed_documents == 2


class _SnapshotWorkspace(_Workspace):
    def __init__(self, commit: str, pages: dict[str, str]) -> None:
        self.commit = commit
        self.pages = pages

    def enumerate(
        self, checkpoint: ExternalSourceUpdatePlan
    ) -> ExternalSourceUpdatePlan:
        return replace(checkpoint, changed_source_keys=tuple(sorted(self.pages)))

    def read_blob(self, commit: str, source_key: str) -> str:
        assert commit == self.commit
        if source_key.endswith("/name"):
            return source_key.split("/")[-2]
        return self.pages[source_key]


def test_sync_state_persists_only_scheduler_and_lease_facts() -> None:
    assert set(ExternalSourceSyncState.__table__.columns.keys()) == {
        "source",
        "upstream_commit",
        "completed_index_fingerprint",
        "reconciliation_incomplete",
        "next_run_at",
        "lease_token",
        "lease_expires_at",
        "last_error_code",
        "last_successful_check_at",
        "last_attempt_started_at",
        "ownership_kind",
        "admission_preference_version",
    }


def test_periodic_dispatch_runs_outside_celery_sync_queue() -> None:
    from app.celery_app import celery_app

    assert celery_app.conf.task_routes[EXTERNAL_SOURCE_DISPATCH_TASK_NAME] == {
        "queue": EXTERNAL_SOURCE_QUEUE_NAME
    }
    assert celery_app.conf.task_routes[EXTERNAL_SOURCE_SYNC_TASK_NAME] == {
        "queue": EXTERNAL_SOURCE_QUEUE_NAME
    }
    assert "dispatch-due-external-sources" not in celery_app.conf.beat_schedule


@pytest.mark.parametrize(
    ("worker_role", "expected_calls"),
    [
        (None, []),
        (CeleryWorkerRole.DOCUMENT, []),
        (
            CeleryWorkerRole.EXTERNAL_SOURCE,
            [],
        ),
    ],
)
def test_worker_ready_leaves_external_source_scheduling_to_api_lifespan(
    monkeypatch: pytest.MonkeyPatch,
    worker_role: CeleryWorkerRole | None,
    expected_calls: list[tuple[str, dict[str, str]]],
) -> None:
    import app.celery_app as celery_module
    from celery import signals

    calls: list[tuple[str, dict[str, str]]] = []
    monkeypatch.setattr(
        celery_module,
        "settings",
        Settings(_env_file=None, celery_worker_role=worker_role),
    )
    monkeypatch.setattr(
        celery_module.celery_app,
        "send_task",
        lambda name, **options: calls.append((name, options)),
    )

    signals.worker_ready.send(sender=object())

    assert [
        call for call in calls if call[0] == EXTERNAL_SOURCE_DISPATCH_TASK_NAME
    ] == expected_calls


def test_invalid_celery_worker_role_fails_configuration_validation() -> None:
    with pytest.raises(ValidationError, match="celery_worker_role"):
        Settings(_env_file=None, celery_worker_role="not-a-worker-role")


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
        index_fingerprint="current-index",
        has_chunks=False,
        embeddings_complete=True,
    )

    assert not external_source_index_state_is_fresh(
        state,
        content_hash="omitted-content",
        index_fingerprint="current-index",
    )
    assert external_source_index_state_is_fresh(
        state,
        content_hash="omitted-content",
        index_fingerprint="current-index",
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

    assert external_source_index_fingerprint(changed) != (
        external_source_index_fingerprint(settings)
    )


def test_pipeline_revisions_select_embedding_only_and_resolution_migrations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(_env_file=None)
    completed = external_source_index_fingerprint(settings)

    embedding_changed = settings.model_copy(
        update={"embedding_model_name": "replacement-embedding-model"}
    )
    embedding_migration = external_source_pipeline_migration(
        completed, embedding_changed
    )
    assert embedding_migration.embedding_only
    assert not embedding_migration.requires_source_enumeration

    with monkeypatch.context() as resolution_patch:
        resolution_patch.setattr(
            indexing_module,
            "EXTERNAL_SOURCE_RESOLUTION_VERSION",
            "external-source-resolution-test-bump",
        )
        resolution_migration = external_source_pipeline_migration(completed, settings)
    assert resolution_migration.resolution
    assert resolution_migration.requires_source_enumeration
    assert not resolution_migration.embedding_only

    monkeypatch.setattr(
        indexing_module,
        "EXTERNAL_SOURCE_DISPLAY_MARKDOWN_CONTRACT_VERSION",
        "external-source-display-markdown-test-bump",
    )
    display_migration = external_source_pipeline_migration(completed, settings)
    assert (
        display_migration.parser,
        display_migration.resolution,
        display_migration.rendering,
        display_migration.embeddings,
    ) == (False, False, True, False)
    assert not display_migration.requires_source_enumeration
    assert display_migration.display_only
    assert not display_migration.embedding_only


def test_display_only_republication_reuses_unchanged_model_text_embedding() -> None:
    settings = Settings(_env_file=None)
    revisions = indexing_module.external_source_pipeline_revisions(settings)
    document = parse_nlab_document("page.md", "# Page\nBody.\n")
    [draft] = build_external_source_chunks(document)
    stored = ExternalSourceDocument(
        source="nlab",
        source_key=document.source_key,
        title=document.title,
        canonical_url=document.canonical_url,
        markdown=document.markdown,
        index_fingerprint=revisions.serialize(),
        chunks=[
            ExternalSourceSearchChunk(
                chunk_key=draft.chunk_key,
                represented_section_keys=list(draft.represented_section_keys),
                kind=draft.kind,
                heading_path=list(draft.heading_path),
                model_text=draft.model_text,
                display_markdown="old display projection",
                search_text=draft.search_text,
                start_offset=draft.start_offset,
                end_offset=draft.end_offset,
                embedding=[1.0] * settings.pgvector_dimensions,
            )
        ],
    )

    reusable = sync_module._reusable_chunk_embeddings(
        indexing_module.external_source_publication_expectation(stored),
        (replace(draft, display_markdown="new display projection"),),
        revisions,
    )

    assert reusable == ((1.0,) * settings.pgvector_dimensions,)


def test_display_only_omission_preserves_surviving_keys_and_vectors() -> None:
    settings = Settings(_env_file=None, pgvector_dimensions=3)
    revisions = indexing_module.external_source_pipeline_revisions(settings)
    source = (
        "[[!include target -- section]]\n\n"
        "Visible alpha paragraph.\n\n"
        "Visible beta paragraph.\n"
    )
    document = parse_nlab_document("page.md", source)
    rebuilt = build_external_source_chunks(
        document,
        config=sync_module.ExternalSourceChunkingConfig(
            soft_min_chars=0, soft_max_chars=30
        ),
    )
    assert [chunk.chunk_key for chunk in rebuilt] == ["lead:part:2", "lead:part:3"]
    stored = ExternalSourceDocument(
        source="nlab",
        source_key=document.source_key,
        title=document.title,
        canonical_url=document.canonical_url,
        markdown=document.markdown,
        index_fingerprint=revisions.serialize(),
        chunks=[
            ExternalSourceSearchChunk(
                chunk_key="lead",
                represented_section_keys=["lead"],
                kind="document",
                heading_path=[],
                model_text="target -- section\n\n",
                display_markdown="old visible include",
                search_text="target section",
                start_offset=0,
                end_offset=source.index("Visible alpha"),
                embedding=[1.0, 1.0, 1.0],
            ),
            *[
                ExternalSourceSearchChunk(
                    chunk_key=draft.chunk_key,
                    represented_section_keys=list(draft.represented_section_keys),
                    kind=draft.kind,
                    heading_path=list(draft.heading_path),
                    model_text=draft.model_text,
                    display_markdown="old display projection",
                    search_text=draft.search_text,
                    start_offset=draft.start_offset,
                    end_offset=draft.end_offset,
                    embedding=[float(index)] * 3,
                )
                for index, draft in enumerate(rebuilt, start=2)
            ],
        ],
    )

    projected = sync_module._display_only_chunk_projection(
        stored,
        document,
        tuple(sorted(stored.chunks, key=lambda chunk: chunk.start_offset)),
        rebuilt,
    )
    reusable = sync_module._reusable_chunk_embeddings(
        indexing_module.external_source_publication_expectation(stored),
        projected,
        revisions,
        expected_dimensions=3,
    )

    assert [chunk.chunk_key for chunk in projected] == [
        "lead:part:2",
        "lead:part:3",
    ]
    assert [chunk.model_text for chunk in projected] == [
        "Visible alpha paragraph.",
        "Visible beta paragraph.\n",
    ]
    assert [(chunk.start_offset, chunk.end_offset) for chunk in projected] == [
        (
            source.index("Visible alpha"),
            source.index("Visible alpha") + len("Visible alpha paragraph."),
        ),
        (source.index("Visible beta"), len(source)),
    ]
    assert reusable == ((2.0, 2.0, 2.0), (3.0, 3.0, 3.0))


def test_chunk_embedding_reuse_is_keyed_per_exact_chunk_across_reorder_and_removal() -> (
    None
):
    settings = Settings(_env_file=None, pgvector_dimensions=3)
    revisions = indexing_module.external_source_pipeline_revisions(settings)
    document = parse_nlab_document("page.md", "# Page\nBody.\n")
    [base] = build_external_source_chunks(document)
    drafts = tuple(
        replace(base, chunk_key=key, model_text=text)
        for key, text in (("a", "alpha"), ("b", "beta"), ("c", "gamma"))
    )
    stored = ExternalSourceDocument(
        source="nlab",
        source_key=document.source_key,
        title=document.title,
        canonical_url=document.canonical_url,
        markdown=document.markdown,
        index_fingerprint=revisions.serialize(),
        chunks=[
            ExternalSourceSearchChunk(
                chunk_key=draft.chunk_key,
                represented_section_keys=list(draft.represented_section_keys),
                kind=draft.kind,
                heading_path=list(draft.heading_path),
                model_text=draft.model_text,
                display_markdown=draft.display_markdown,
                search_text=draft.search_text,
                start_offset=draft.start_offset,
                end_offset=draft.end_offset,
                embedding=[float(index)] * 3,
            )
            for index, draft in enumerate(drafts, start=1)
        ],
    )

    reusable = sync_module._reusable_chunk_embeddings(
        indexing_module.external_source_publication_expectation(stored),
        (drafts[2], drafts[0]),
        revisions,
        expected_dimensions=3,
    )

    assert reusable == ((3.0, 3.0, 3.0), (1.0, 1.0, 1.0))


def test_chunk_embedding_reuse_recomputes_only_changed_missing_or_invalid_chunks() -> (
    None
):
    settings = Settings(_env_file=None, pgvector_dimensions=3)
    revisions = indexing_module.external_source_pipeline_revisions(settings)
    document = parse_nlab_document("page.md", "# Page\nBody.\n")
    [base] = build_external_source_chunks(document)
    drafts = tuple(
        replace(base, chunk_key=key, model_text=text)
        for key, text in (("a", "alpha"), ("b", "beta"), ("c", "gamma"))
    )
    stored = ExternalSourceDocument(
        source="nlab",
        source_key=document.source_key,
        title=document.title,
        canonical_url=document.canonical_url,
        markdown=document.markdown,
        index_fingerprint=revisions.serialize(),
        chunks=[
            ExternalSourceSearchChunk(
                chunk_key=draft.chunk_key,
                represented_section_keys=list(draft.represented_section_keys),
                kind=draft.kind,
                heading_path=list(draft.heading_path),
                model_text=draft.model_text,
                display_markdown=draft.display_markdown,
                search_text=draft.search_text,
                start_offset=draft.start_offset,
                end_offset=draft.end_offset,
                embedding=(
                    [1.0, 1.0, 1.0]
                    if draft.chunk_key == "a"
                    else [2.0, 2.0, 2.0]
                    if draft.chunk_key == "b"
                    else [3.0, 3.0]
                ),
            )
            for draft in drafts
        ],
    )

    reusable = sync_module._reusable_chunk_embeddings(
        indexing_module.external_source_publication_expectation(stored),
        (drafts[0], replace(drafts[1], model_text="changed"), drafts[2]),
        revisions,
        expected_dimensions=3,
    )

    assert reusable == ((1.0, 1.0, 1.0), None, None)

    changed_revisions = indexing_module.external_source_pipeline_revisions(
        settings.model_copy(update={"embedding_model_name": "replacement"})
    )
    assert sync_module._reusable_chunk_embeddings(
        indexing_module.external_source_publication_expectation(stored),
        drafts,
        changed_revisions,
        expected_dimensions=3,
    ) == (None, None, None)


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
        execution = second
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
        assert state.last_error_code == "sync_failed"
        assert state.last_error_code == "sync_failed"
        assert state.next_run_at is not None
        assert state.next_run_at.replace(tzinfo=UTC) == start + timedelta(
            hours=6, minutes=13
        )
        assert state.lease_token is None


async def test_renewed_short_lease_supports_long_task_and_recovers_after_expiry(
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

        # The separate heartbeat thread renews even while the task blocks.
        for minute in range(1, 181):
            tick = start + timedelta(minutes=minute)
            assert await service.acquire_lease("nlab", now=tick) is None
            await service.heartbeat("nlab", token, now=tick)
        after_blocking = start + blocking_phase
        assert state.lease_expires_at is not None
        heartbeat_expiry = state.lease_expires_at.replace(tzinfo=UTC)
        assert heartbeat_expiry == after_blocking + DEFAULT_LEASE_DURATION
        assert heartbeat_expiry > acquired_expiry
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


async def test_fresh_default_local_sources_are_due_when_dispatcher_executes(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await _initialize_preferences(session_factory)
    publisher = _Publisher()

    admissions = await dispatch_due_external_sources(session_factory, publisher)

    assert [admission.source for admission in admissions] == ["nlab", "stacks"]
    assert [source for source, _token, _version in publisher.calls] == [
        "nlab",
        "stacks",
    ]


async def test_dispatch_honors_active_lease_and_future_due_time(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await _initialize_preferences(session_factory)
    now = datetime(2026, 1, 1, tzinfo=UTC)
    async with session_factory() as session:
        active_token = await ExternalSourceSyncStateService(session).acquire_lease(
            "nlab", now=now
        )
        assert active_token is not None
        session.add(
            ExternalSourceSyncState(
                source="stacks",
                next_run_at=now + timedelta(hours=1),
            )
        )
        await session.commit()
    publisher = _Publisher()

    admissions = await dispatch_due_external_sources(
        session_factory,
        publisher,
        now=now,
    )

    assert admissions == ()
    assert publisher.calls == []


async def test_weekly_schedule_offline_startup_and_no_change_check(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    async with session_factory() as session:
        await ExternalSourceSettingsService(session).update(
            ExternalSourcePreferenceSource.STACKS, enabled=False
        )
    publisher = _Publisher()
    [first] = await dispatch_due_external_sources(session_factory, publisher, now=start)
    async with session_factory() as session, session.begin():
        service = ExternalSourceSyncStateService(session)
        token = await service.claim_admission("nlab", first.lease_token, now=start)
        await service.record_success("nlab", token, "snapshot-a", now=start)
    assert (
        await dispatch_due_external_sources(
            session_factory, publisher, now=start + timedelta(days=6)
        )
        == ()
    )
    after_offline = start + timedelta(days=10)
    triggers = await asyncio.gather(
        *(
            dispatch_due_external_sources(session_factory, publisher, now=after_offline)
            for _ in range(8)
        )
    )
    [current] = [item for result in triggers for item in result]
    assert current.lease_token != first.lease_token
    finished = after_offline + timedelta(seconds=15)
    async with session_factory() as session, session.begin():
        service = ExternalSourceSyncStateService(session)
        token = await service.claim_admission(
            "nlab", current.lease_token, now=after_offline
        )
        # The upstream checkpoint is unchanged, but this is a successful check.
        await service.record_success("nlab", token, "snapshot-a", now=finished)
    async with session_factory() as session:
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None
        assert state.last_successful_check_at == finished
        assert state.next_run_at == finished + timedelta(days=7)
    assert (
        await dispatch_due_external_sources(
            session_factory,
            publisher,
            now=finished + timedelta(days=7, microseconds=-1),
        )
        == ()
    )
    assert (
        len(
            await dispatch_due_external_sources(
                session_factory, publisher, now=finished + timedelta(days=7)
            )
        )
        == 1
    )


async def test_concurrent_first_use_has_one_admission_per_source(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    publisher = _Publisher()
    now = datetime.now(UTC)
    triggers = await asyncio.gather(
        *(
            dispatch_due_external_sources(session_factory, publisher, now=now)
            for _ in range(8)
        )
    )
    assert sorted(item.source for result in triggers for item in result) == [
        "nlab",
        "stacks",
    ]
    assert len(publisher.calls) == 2


async def test_wikipedia_uses_source_specific_weekly_fingerprint(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    fingerprints = indexing_module.external_source_index_fingerprints(
        Settings(_env_file=None)
    )
    assert fingerprints["wikipedia"] != fingerprints["nlab"]
    async with session_factory() as session:
        preferences = ExternalSourceSettingsService(session)
        await preferences.update(ExternalSourcePreferenceSource.NLAB, enabled=False)
        await preferences.update(ExternalSourcePreferenceSource.STACKS, enabled=False)
        await preferences.update(ExternalSourcePreferenceSource.WIKIPEDIA, enabled=True)
        service = ExternalSourceSyncStateService(session)
        token = await service.acquire_lease("wikipedia", now=start)
        assert token is not None
        await service.record_success(
            "wikipedia",
            token,
            "immutable-archive",
            now=start,
            index_fingerprint=fingerprints["wikipedia"],
        )
        await session.commit()
    publisher = _Publisher()
    assert (
        await dispatch_due_external_sources(
            session_factory,
            publisher,
            now=start + timedelta(days=1),
            index_fingerprints=fingerprints,
        )
        == ()
    )
    [due] = await dispatch_due_external_sources(
        session_factory,
        publisher,
        now=start + timedelta(days=7),
        index_fingerprints=fingerprints,
    )
    assert due.source == "wikipedia"


async def test_queued_delay_republishes_same_admission_then_stale_execution_is_fenced(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    async with session_factory() as session:
        await ExternalSourceSettingsService(session).update(
            ExternalSourcePreferenceSource.STACKS, enabled=False
        )
    publisher = _Publisher()
    [queued] = await dispatch_due_external_sources(
        session_factory, publisher, now=start
    )
    for interval in range(1, 19):
        now = start + interval * QUEUED_REDELIVERY_INTERVAL
        [redelivery] = await dispatch_due_external_sources(
            session_factory, publisher, now=now
        )
        assert redelivery == queued
    async with session_factory() as session, session.begin():
        service = ExternalSourceSyncStateService(session)
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None
        assert state.last_attempt_started_at is None
        assert state.last_successful_check_at is None
        started = start + timedelta(hours=3)
        old_execution = await service.claim_admission(
            "nlab", queued.lease_token, now=started
        )
        with pytest.raises(ExternalSourceLeaseLostError):
            await service.claim_admission("nlab", queued.lease_token, now=started)
    assert (
        await dispatch_due_external_sources(session_factory, publisher, now=started)
        == ()
    )
    recovered_at = started + DEFAULT_LEASE_DURATION
    [recovered] = await dispatch_due_external_sources(
        session_factory, publisher, now=recovered_at
    )
    assert recovered.lease_token != queued.lease_token
    async with session_factory() as session, session.begin():
        service = ExternalSourceSyncStateService(session)
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None and state.reconciliation_incomplete
        for settle in (
            service.heartbeat("nlab", old_execution, now=recovered_at),
            service.record_success("nlab", old_execution, "obsolete", now=recovered_at),
            service.record_failure("nlab", old_execution, "obsolete", now=recovered_at),
            service.record_stopped(
                "nlab", old_execution, "interrupted", now=recovered_at
            ),
        ):
            with pytest.raises(ExternalSourceLeaseLostError):
                await settle
        assert state.lease_token == recovered.lease_token
        assert state.upstream_commit is None


async def test_failure_interruption_and_local_repair_preserve_upstream_success(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    async with session_factory() as session, session.begin():
        service = ExternalSourceSyncStateService(session)
        token = await service.acquire_lease("nlab", now=start)
        assert token is not None
        await service.record_success("nlab", token, "snapshot", now=start)
        token = await service.acquire_lease("nlab", now=start + timedelta(hours=1))
        assert token is not None
        await service.record_projection_success(
            "nlab", token, "new-pipeline", now=start + timedelta(hours=1)
        )
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None
        assert state.last_successful_check_at == start
        assert state.next_run_at == start + timedelta(hours=1)
        failed_at = start + timedelta(days=7)
        token = await service.acquire_lease("nlab", now=failed_at)
        assert token is not None
        await service.record_failure("nlab", token, "network_failed", now=failed_at)
        assert state.last_successful_check_at == start
        assert state.next_run_at == failed_at + timedelta(hours=6)
        resumed_at = failed_at + timedelta(hours=6)
        token = await service.acquire_lease("nlab", now=resumed_at)
        assert token is not None
        await service.record_stopped("nlab", token, "interrupted", now=resumed_at)
        assert state.last_successful_check_at == start
        assert state.next_run_at == resumed_at


async def test_reenable_preserves_success_date_and_replaces_obsolete_queued_preference(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    async with session_factory() as session:
        preferences = ExternalSourceSettingsService(session)
        await preferences.update(ExternalSourcePreferenceSource.STACKS, enabled=False)
        service = ExternalSourceSyncStateService(session)
        token = await service.acquire_lease("nlab", now=start)
        assert token is not None
        await service.record_success("nlab", token, "snapshot", now=start)
        await session.commit()
        await preferences.update(ExternalSourcePreferenceSource.NLAB, enabled=False)
        await preferences.update(ExternalSourcePreferenceSource.NLAB, enabled=True)
    publisher = _Publisher()
    assert (
        await dispatch_due_external_sources(
            session_factory, publisher, now=start + timedelta(days=1)
        )
        == ()
    )
    now = start + timedelta(days=7)
    [old] = await dispatch_due_external_sources(session_factory, publisher, now=now)
    async with session_factory() as session:
        preferences = ExternalSourceSettingsService(session)
        await preferences.update(ExternalSourcePreferenceSource.NLAB, enabled=False)
        assert (
            await dispatch_due_external_sources(session_factory, publisher, now=now)
            == ()
        )
        await preferences.update(ExternalSourcePreferenceSource.NLAB, enabled=True)
    [new] = await dispatch_due_external_sources(session_factory, publisher, now=now)
    assert new.lease_token != old.lease_token
    assert new.preference_version > old.preference_version


async def test_local_repair_is_due_before_weekly_check_but_failure_backoff_is_kept(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    async with session_factory() as session:
        await ExternalSourceSettingsService(session).list()
        service = ExternalSourceSyncStateService(session)
        for source in ("nlab", "stacks"):
            token = await service.acquire_lease(source, now=start)
            assert token is not None
            await service.record_success(
                source, token, "snapshot", index_fingerprint="old", now=start
            )
        await session.commit()
    publisher = _Publisher()
    admissions = await dispatch_due_external_sources(
        session_factory,
        publisher,
        now=start + timedelta(hours=1),
        index_fingerprints={"nlab": "new", "stacks": "new"},
    )
    assert len(admissions) == 2
    async with session_factory() as session, session.begin():
        service = ExternalSourceSyncStateService(session)
        for admission in admissions:
            token = await service.claim_admission(
                admission.source, admission.lease_token, now=start + timedelta(hours=1)
            )
            await service.record_failure(
                admission.source, token, "repair_failed", now=start + timedelta(hours=1)
            )
    assert (
        await dispatch_due_external_sources(
            session_factory,
            publisher,
            now=start + timedelta(hours=2),
            index_fingerprints={"nlab": "new", "stacks": "new"},
        )
        == ()
    )


async def test_interrupted_early_sync_is_due_after_reenable_before_weekly_date(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    async with session_factory() as session:
        preferences = ExternalSourceSettingsService(session)
        await preferences.update(ExternalSourcePreferenceSource.STACKS, enabled=False)
        service = ExternalSourceSyncStateService(session)
        token = await service.acquire_lease("nlab", now=start)
        assert token is not None
        await service.record_success("nlab", token, "snapshot-a", now=start)
        token = await service.acquire_lease("nlab", now=start + timedelta(hours=1))
        assert token is not None
        await service.mark_reconciliation_started(
            "nlab", token, now=start + timedelta(hours=1)
        )
        await service.record_stopped(
            "nlab", token, "preference_changed", now=start + timedelta(hours=1)
        )
        await session.commit()
        await preferences.update(ExternalSourcePreferenceSource.NLAB, enabled=False)
        await preferences.update(ExternalSourcePreferenceSource.NLAB, enabled=True)
    [recovery] = await dispatch_due_external_sources(
        session_factory, _Publisher(), now=start + timedelta(hours=2)
    )
    assert recovery.source == "nlab"


async def test_document_publications_survive_failure_and_retry_skips_fresh_work(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _initialize_preferences(session_factory)
    settings = Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://test:test@127.0.0.1:1/unused_test",
        pgvector_dimensions=1024,
        embedding_batch_size=32,
        external_source_embedding_group_max_documents=1,
        external_source_corpora_dir=tmp_path,
    )
    failing_runtime = _EmbeddingRuntime(1024, fail_on_call=2)
    synchronizer = ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=failing_runtime,
    )
    monkeypatch.setattr(synchronizer, "_workspace", lambda _source: _Workspace())
    parsed: list[str] = []
    identity_scans: list[str] = []
    parse_document = sync_module.parse_external_source_file
    identity_scan = sync_module.discover_external_source_identities

    def record_parse(source: str, source_key: str, raw_source: str, **kwargs):
        parsed.append(source_key)
        return parse_document(source, source_key, raw_source, **kwargs)

    def record_identity_scan(
        source: str, source_key: str, raw_source: str | None = None, **kwargs
    ):
        identity_scans.append(source_key)
        return identity_scan(source, source_key, raw_source, **kwargs)

    monkeypatch.setattr(sync_module, "parse_external_source_file", record_parse)
    monkeypatch.setattr(
        sync_module, "discover_external_source_identities", record_identity_scan
    )
    token, version = await _admit_nlab(session_factory)

    with pytest.raises(RuntimeError, match="injected embedding failure"):
        await synchronizer.synchronize_admitted(
            "nlab", lease_token=token, preference_version=version
        )

    assert parsed == ["pages/1/content.md", "pages/2/content.md"]
    assert identity_scans == ["pages/1/content.md", "pages/2/content.md"]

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

    retry_runtime = _EmbeddingRuntime(1024)
    retry = ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=retry_runtime,
    )
    monkeypatch.setattr(retry, "_workspace", lambda _source: _Workspace())
    parsed.clear()
    identity_scans.clear()
    retry_token, retry_version = await _admit_nlab(session_factory)
    result = await retry.synchronize_admitted(
        "nlab", lease_token=retry_token, preference_version=retry_version
    )

    assert result.changed_documents == 1
    assert retry_runtime.calls == 1
    assert parsed == ["pages/1/content.md", "pages/2/content.md"]
    assert identity_scans == ["pages/1/content.md", "pages/2/content.md"]
    assert len(result.identity_discovery) == 1
    diagnostics = result.identity_discovery[0]
    assert diagnostics.candidate_count == 2
    assert diagnostics.full_parser_invocation_count == 2
    assert diagnostics.identity_scan_invocation_count == 2
    async with session_factory() as session:
        assert len(list(await session.scalars(select(ExternalSourceDocument)))) == 2
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None
        assert state.upstream_commit == _Workspace.commit
        assert state.last_error_code is None
        assert state.last_error_code is None

    changed_runtime = _EmbeddingRuntime(1024)
    changed_model = ExternalSourceSynchronizer(
        session_factory,
        settings=settings.model_copy(
            update={"embedding_model_name": "replacement-embedding-model"}
        ),
        embedding_runtime=changed_runtime,
    )
    monkeypatch.setattr(
        changed_model,
        "_workspace",
        lambda _source: (_ for _ in ()).throw(
            AssertionError("embedding migration must not access Git")
        ),
    )
    changed_token, changed_version = await _admit_nlab(session_factory)
    changed_result = await changed_model.synchronize_admitted(
        "nlab",
        lease_token=changed_token,
        preference_version=changed_version,
    )
    # Embedding-only migrations operate from stored model_text and do not parse or
    # republish the canonical document projection.
    assert changed_result.changed_documents == 2
    assert changed_runtime.calls == 2
    assert changed_result.inference_call_count == 2
    assert changed_result.effective_batch_sizes == (1, 1)


async def test_lightweight_catalog_resolves_link_to_later_candidate(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _initialize_preferences(session_factory)
    workspace = _SnapshotWorkspace(
        "d" * 40,
        {
            "pages/1/content.md": "# First\nSee [[2]].\n",
            "pages/2/content.md": "# Second\nTarget body.\n",
        },
    )
    settings = Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://test:test@127.0.0.1:1/unused_test",
        pgvector_dimensions=1024,
        external_source_corpora_dir=tmp_path,
    )
    discovery_progress: list[
        tuple[int, tuple[sync_module.ExternalSourceIdentityDiscoveryDiagnostics, ...]]
    ] = []

    def record_progress(progress: sync_module.ExternalSourceSyncProgress) -> None:
        if progress.stage == "identity-discovery":
            discovery_progress.append((len(parsed), progress.identity_discovery))

    synchronizer = ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(1024),
        progress_reporter=record_progress,
    )
    monkeypatch.setattr(synchronizer, "_workspace", lambda _source: workspace)
    parsed: list[str] = []
    identity_scans: list[str] = []
    parse_document = sync_module.parse_external_source_file
    identity_scan = sync_module.discover_external_source_identities

    def record_parse(source: str, source_key: str, raw_source: str, **kwargs):
        parsed.append(source_key)
        return parse_document(source, source_key, raw_source, **kwargs)

    def record_identity_scan(
        source: str, source_key: str, raw_source: str | None = None, **kwargs
    ):
        identity_scans.append(source_key)
        return identity_scan(source, source_key, raw_source, **kwargs)

    monkeypatch.setattr(sync_module, "parse_external_source_file", record_parse)
    monkeypatch.setattr(
        sync_module, "discover_external_source_identities", record_identity_scan
    )
    token, version = await _admit_nlab(session_factory)

    result = await synchronizer.synchronize_admitted(
        "nlab", lease_token=token, preference_version=version
    )

    assert result.changed_documents == 2
    assert parsed[:2] == ["pages/1/content.md", "pages/2/content.md"]
    assert identity_scans[:2] == ["pages/1/content.md", "pages/2/content.md"]
    assert discovery_progress[0] == (0, ())
    assert result.identity_discovery[0].full_parser_invocation_count == 2
    assert result.identity_discovery[0].identity_scan_invocation_count == 2
    async with session_factory() as session:
        assert await ExternalSourceRepository(session).document_references(
            "nlab", "pages/1/content.md"
        ) == ({"source": "nlab", "article": "pages/2/content.md"},)


@pytest.mark.parametrize(
    ("setting_name", "replacement"),
    [
        ("external_source_chunk_soft_min_chars", 601),
        ("external_source_chunk_soft_max_chars", 9_999),
        ("EXTERNAL_SOURCE_CHUNKER_VERSION", "external-source-chunker-next"),
    ],
)
async def test_chunk_policy_change_republishes_without_reembedding_unchanged_inputs(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setting_name: str,
    replacement: int | str,
) -> None:
    await _initialize_preferences(session_factory)
    settings = Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://test:test@127.0.0.1:1/unused_test",
        pgvector_dimensions=1024,
        external_source_corpora_dir=tmp_path,
    )

    async def synchronize_once(
        current_settings: Settings,
        runtime: _EmbeddingRuntime,
        *,
        permit_workspace: bool = True,
    ) -> ExternalSourceSyncResult:
        synchronizer = ExternalSourceSynchronizer(
            session_factory,
            settings=current_settings,
            embedding_runtime=runtime,
        )
        monkeypatch.setattr(
            synchronizer,
            "_workspace",
            (
                (lambda _source: _Workspace())
                if permit_workspace
                else lambda _source: (_ for _ in ()).throw(
                    AssertionError("stored projection migration must not access Git")
                )
            ),
        )
        token, version = await _admit_nlab(session_factory)
        return await synchronizer.synchronize_admitted(
            "nlab", lease_token=token, preference_version=version
        )

    baseline_runtime = _EmbeddingRuntime(1024)
    baseline = await synchronize_once(settings, baseline_runtime)
    assert baseline.changed_documents == 2
    assert baseline_runtime.calls == 1
    assert baseline.inference_call_count == 1
    assert baseline.requested_vector_count == 2
    assert baseline.effective_batch_sizes == (2,)
    assert baseline.oversized_single_item_batches == 0

    if setting_name == "EXTERNAL_SOURCE_CHUNKER_VERSION":
        monkeypatch.setattr(indexing_module, setting_name, replacement)
        changed_settings = settings
    else:
        changed_settings = settings.model_copy(update={setting_name: replacement})
    rebuilt_sources: list[str] = []
    build_chunks = stored_projection_module.build_external_source_chunks

    def record_rebuild(document, *, config):
        rebuilt_sources.append(document.source_key)
        return build_chunks(document, config=config)

    monkeypatch.setattr(
        stored_projection_module, "build_external_source_chunks", record_rebuild
    )
    changed_runtime = _EmbeddingRuntime(1024)
    changed = await synchronize_once(
        changed_settings, changed_runtime, permit_workspace=False
    )
    assert changed.changed_documents == 2
    assert changed.parsed_documents == 0
    assert changed.vectors_reused == 2
    assert changed.vectors_computed == 0
    assert changed_runtime.calls == 0
    assert sorted(rebuilt_sources) == ["pages/1/content.md", "pages/2/content.md"]
    assert changed.current_commit == baseline.current_commit
    async with session_factory() as session:
        records = list(await session.scalars(select(ExternalSourceDocument)))
        assert len(records) == 2
        assert all(
            record.index_fingerprint
            == external_source_index_fingerprint(changed_settings)
            for record in records
        )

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
    retry_runtime = _EmbeddingRuntime(1024)
    retry = await synchronize_once(changed_settings, retry_runtime)
    assert retry.changed_documents == 0
    assert retry_runtime.calls == 0
    assert len(rebuilt_sources) == 2


async def test_display_projection_migration_uses_only_stored_snapshot_and_vectors(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _initialize_preferences(session_factory)
    settings = Settings(
        _env_file=None,
        pgvector_dimensions=1024,
        external_source_corpora_dir=tmp_path,
    )

    baseline_runtime = _EmbeddingRuntime(1024)
    baseline = ExternalSourceSynchronizer(
        session_factory, settings=settings, embedding_runtime=baseline_runtime
    )
    monkeypatch.setattr(baseline, "_workspace", lambda _source: _Workspace())
    token, version = await _admit_nlab(session_factory)
    await baseline.synchronize_admitted(
        "nlab", lease_token=token, preference_version=version
    )

    async with session_factory() as session:
        before_rows = tuple(
            (*row[:-1], tuple(row[-1]))
            for row in (
                (
                    await session.execute(
                        select(
                            ExternalSourceDocument.source_key,
                            ExternalSourceSearchChunk.chunk_key,
                            ExternalSourceSearchChunk.model_text,
                            ExternalSourceSearchChunk.start_offset,
                            ExternalSourceSearchChunk.end_offset,
                            ExternalSourceSearchChunk.embedding,
                        )
                        .join(ExternalSourceDocument)
                        .order_by(
                            ExternalSourceDocument.source_key,
                            ExternalSourceSearchChunk.chunk_key,
                        )
                    )
                )
                .tuples()
                .all()
            )
        )

    monkeypatch.setattr(
        indexing_module,
        "EXTERNAL_SOURCE_DISPLAY_MARKDOWN_CONTRACT_VERSION",
        "external-source-display-markdown-test-bump",
    )
    runtime = _EmbeddingRuntime(1024)
    migration = ExternalSourceSynchronizer(
        session_factory, settings=settings, embedding_runtime=runtime
    )
    monkeypatch.setattr(
        migration,
        "_workspace",
        lambda _source: (_ for _ in ()).throw(
            AssertionError("display migration must not access Git")
        ),
    )
    started = datetime.now(UTC)
    token, version = await _admit_nlab(session_factory)
    result = await migration.synchronize_admitted(
        "nlab", lease_token=token, preference_version=version
    )

    assert result.changed_documents == 2
    assert result.parsed_documents == 0
    assert result.vectors_reused == 2
    assert result.vectors_computed == 0
    assert runtime.calls == 0
    async with session_factory() as session:
        after_rows = tuple(
            (*row[:-1], tuple(row[-1]))
            for row in (
                (
                    await session.execute(
                        select(
                            ExternalSourceDocument.source_key,
                            ExternalSourceSearchChunk.chunk_key,
                            ExternalSourceSearchChunk.model_text,
                            ExternalSourceSearchChunk.start_offset,
                            ExternalSourceSearchChunk.end_offset,
                            ExternalSourceSearchChunk.embedding,
                        )
                        .join(ExternalSourceDocument)
                        .order_by(
                            ExternalSourceDocument.source_key,
                            ExternalSourceSearchChunk.chunk_key,
                        )
                    )
                )
                .tuples()
                .all()
            )
        )
        state = await session.get(ExternalSourceSyncState, "nlab")
    assert after_rows == before_rows
    assert state is not None and state.next_run_at is not None
    assert state.next_run_at.replace(tzinfo=UTC) >= started
    assert state.next_run_at.replace(tzinfo=UTC) <= datetime.now(UTC)


async def test_partial_projection_retry_repairs_every_mismatched_document_before_stamp(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _initialize_preferences(session_factory)
    settings = Settings(
        _env_file=None,
        pgvector_dimensions=1024,
        external_source_corpora_dir=tmp_path,
    )
    baseline = ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(1024),
    )
    monkeypatch.setattr(baseline, "_workspace", lambda _source: _Workspace())
    token, version = await _admit_nlab(session_factory)
    await baseline.synchronize_admitted(
        "nlab", lease_token=token, preference_version=version
    )

    monkeypatch.setattr(
        indexing_module,
        "EXTERNAL_SOURCE_DISPLAY_MARKDOWN_CONTRACT_VERSION",
        "external-source-display-markdown-test-bump",
    )
    target = external_source_index_fingerprint(settings)
    async with session_factory() as session, session.begin():
        first = await session.scalar(
            select(ExternalSourceDocument)
            .where(ExternalSourceDocument.source == "nlab")
            .order_by(ExternalSourceDocument.source_key)
            .limit(1)
        )
        assert first is not None
        first.index_fingerprint = target
        session.add(
            ExternalSourceProjectionStale(
                owner_source="nlab",
                owner_source_key=first.source_key,
                generation=1,
            )
        )

    migration_runtime = _EmbeddingRuntime(1024)
    migration = ExternalSourceSynchronizer(
        session_factory, settings=settings, embedding_runtime=migration_runtime
    )
    monkeypatch.setattr(
        migration,
        "_workspace",
        lambda _source: (_ for _ in ()).throw(
            AssertionError("projection retry must finish from PostgreSQL")
        ),
    )
    token, version = await _admit_nlab(session_factory)
    migration_result = await migration.synchronize_admitted(
        "nlab", lease_token=token, preference_version=version
    )

    assert migration_result.changed_documents == 1
    assert migration_result.parsed_documents == 0
    assert migration_runtime.calls == 0
    async with session_factory() as session:
        document_fingerprints = set(
            await session.scalars(
                select(ExternalSourceDocument.index_fingerprint).where(
                    ExternalSourceDocument.source == "nlab"
                )
            )
        )
        state = await session.get(ExternalSourceSyncState, "nlab")
        stale = list(await session.scalars(select(ExternalSourceProjectionStale)))
    assert document_fingerprints == {target}
    assert state is not None and state.completed_index_fingerprint == target
    assert len(stale) == 1

    retry_runtime = _EmbeddingRuntime(1024)
    retry = ExternalSourceSynchronizer(
        session_factory, settings=settings, embedding_runtime=retry_runtime
    )
    monkeypatch.setattr(retry, "_workspace", lambda _source: _Workspace())
    token, version = await _admit_nlab(session_factory)
    retry_result = await retry.synchronize_admitted(
        "nlab", lease_token=token, preference_version=version
    )
    assert retry_result.parsed_documents == 0
    assert retry_runtime.calls == 0
    async with session_factory() as session:
        assert not list(await session.scalars(select(ExternalSourceProjectionStale)))


async def test_projection_migration_rejects_mixed_document_fingerprint(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _initialize_preferences(session_factory)
    settings = Settings(
        _env_file=None,
        pgvector_dimensions=1024,
        external_source_corpora_dir=tmp_path,
    )
    baseline = ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(1024),
    )
    monkeypatch.setattr(baseline, "_workspace", lambda _source: _Workspace())
    token, version = await _admit_nlab(session_factory)
    await baseline.synchronize_admitted(
        "nlab", lease_token=token, preference_version=version
    )

    async with session_factory() as session, session.begin():
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None and state.completed_index_fingerprint is not None
        global_prior = state.completed_index_fingerprint
        first = await session.scalar(
            select(ExternalSourceDocument)
            .where(ExternalSourceDocument.source == "nlab")
            .order_by(ExternalSourceDocument.source_key)
            .limit(1)
        )
        assert first is not None
        first.index_fingerprint = "unexpected-mixed-fingerprint"

    monkeypatch.setattr(
        indexing_module,
        "EXTERNAL_SOURCE_DISPLAY_MARKDOWN_CONTRACT_VERSION",
        "external-source-display-markdown-test-bump",
    )
    target = external_source_index_fingerprint(settings)
    migration = ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(1024),
    )
    monkeypatch.setattr(
        migration,
        "_workspace",
        lambda _source: (_ for _ in ()).throw(
            AssertionError("mixed stored migration must fail before Git")
        ),
    )
    token, version = await _admit_nlab(session_factory)

    with pytest.raises(RuntimeError, match="mixed document fingerprint"):
        await migration.synchronize_admitted(
            "nlab", lease_token=token, preference_version=version
        )

    async with session_factory() as session:
        state = await session.get(ExternalSourceSyncState, "nlab")
        fingerprints = list(
            await session.scalars(
                select(ExternalSourceDocument.index_fingerprint)
                .where(ExternalSourceDocument.source == "nlab")
                .order_by(ExternalSourceDocument.source_key)
            )
        )
    assert state is not None and state.completed_index_fingerprint == global_prior
    assert fingerprints[0] == "unexpected-mixed-fingerprint"
    assert target not in fingerprints


async def test_projection_completion_rejects_partially_migrated_corpus(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _initialize_preferences(session_factory)
    settings = Settings(
        _env_file=None,
        pgvector_dimensions=1024,
        external_source_corpora_dir=tmp_path,
    )
    synchronizer = ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(1024),
    )
    monkeypatch.setattr(synchronizer, "_workspace", lambda _source: _Workspace())
    token, version = await _admit_nlab(session_factory)
    await synchronizer.synchronize_admitted(
        "nlab", lease_token=token, preference_version=version
    )

    legacy = "stale-development-fingerprint"
    target = external_source_index_fingerprint(settings)
    async with session_factory() as session, session.begin():
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None
        state.completed_index_fingerprint = legacy
        document = await session.scalar(
            select(ExternalSourceDocument)
            .where(ExternalSourceDocument.source == "nlab")
            .order_by(ExternalSourceDocument.source_key)
            .limit(1)
        )
        assert document is not None
        document.index_fingerprint = legacy

    token, version = await _admit_nlab(session_factory)
    with pytest.raises(RuntimeError, match="partially migrated"):
        await synchronizer._record_projection_success(
            ExternalSource.NLAB,
            token,
            preference_version=version,
            index_fingerprint=target,
        )
    async with session_factory() as session:
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None
        assert state.completed_index_fingerprint == legacy
        await ExternalSourceSyncStateService(session).record_stopped(
            "nlab", token, "test_cleanup"
        )
        await session.commit()


async def test_reused_vector_publication_rejects_chunk_input_race(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _initialize_preferences(session_factory)
    settings = Settings(
        _env_file=None,
        pgvector_dimensions=1024,
        external_source_corpora_dir=tmp_path,
    )
    synchronizer = ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(1024),
    )
    monkeypatch.setattr(synchronizer, "_workspace", lambda _source: _Workspace())
    token, version = await _admit_nlab(session_factory)
    await synchronizer.synchronize_admitted(
        "nlab", lease_token=token, preference_version=version
    )

    document = parse_nlab_document(
        "pages/1/content.md",
        "# Page\n\nA complete indexed page.",
        title="First",
    )
    chunks = build_external_source_chunks(document)
    async with session_factory() as session:
        existing = await session.scalar(
            select(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source == "nlab",
                ExternalSourceDocument.source_key == document.source_key,
            )
            .options(selectinload(ExternalSourceDocument.chunks))
        )
        assert existing is not None
        expectation = indexing_module.external_source_publication_expectation(existing)
        reusable = sync_module._reusable_chunk_embeddings(
            expectation,
            chunks,
            indexing_module.external_source_pipeline_revisions(settings),
            expected_dimensions=settings.pgvector_dimensions,
        )
        content_hash = existing.content_hash
        index_fingerprint = existing.index_fingerprint
    runtime = _EmbeddingRuntime(1024)
    prepared = await indexing_module.prepare_external_source_document(
        document,
        chunks,
        embedding_runtime=runtime,
        settings=settings,
        content_hash=content_hash,
        index_fingerprint=index_fingerprint,
        reusable_embeddings=reusable,
    )
    assert runtime.calls == 0

    async with session_factory() as session, session.begin():
        raced_chunk = await session.scalar(
            select(ExternalSourceSearchChunk)
            .join(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source == "nlab",
                ExternalSourceDocument.source_key == document.source_key,
            )
            .limit(1)
        )
        assert raced_chunk is not None
        raced_chunk.model_text = f"{raced_chunk.model_text} raced"

    token, version = await _admit_nlab(session_factory)
    with pytest.raises(RuntimeError, match="generation changed"):
        await indexing_module.publish_prepared_external_source_document(
            session_factory,
            prepared,
            source="nlab",
            lease_token=token,
            preference_version=version,
            expected_existing=expectation,
        )
    async with session_factory() as session:
        await ExternalSourceSyncStateService(session).record_stopped(
            "nlab", token, "test_cleanup"
        )
        await session.commit()


async def test_full_manifest_reconciliation_restores_content_after_partial_run(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _initialize_preferences(session_factory)
    settings = Settings(
        _env_file=None,
        pgvector_dimensions=1024,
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
        _EmbeddingRuntime(1024),
    )

    failed_snapshot = _SnapshotWorkspace(
        "b" * 40,
        {"pages/new/content.md": "# New\n\nThis preparation fails."},
    )
    with pytest.raises(RuntimeError, match="injected embedding failure"):
        await run_snapshot(failed_snapshot, _EmbeddingRuntime(1024, fail_on_call=1))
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
        _EmbeddingRuntime(1024),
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
