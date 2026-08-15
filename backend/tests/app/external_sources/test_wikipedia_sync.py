from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from uuid import UUID

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.external_sources.background_sync import ExternalSourceSyncStateService
from app.external_sources.models import (
    ExternalSourceDocument,
    ExternalSourcePreferenceSource,
    ExternalSourceSyncState,
)
from app.external_sources.service import (
    fetch_external_source,
    search_external_sources,
)
from app.external_sources.wikipedia_sync import (
    WikipediaExternalSourceSynchronizer,
    wikipedia_article_to_document,
)
from app.external_sources.wikipedia_zim import (
    PreparedWikipediaSnapshot,
    WikipediaArticle,
    WikipediaArticleDescriptor,
    WikipediaZimImportError,
)
from app.settings.external_sources import ExternalSourceSettingsService


class _EmbeddingRuntime:
    def __init__(self, dimensions: int, *, fail_on_call: int | None = None) -> None:
        self.dimensions = dimensions
        self.fail_on_call = fail_on_call
        self.calls = 0

    def embed_texts(self, texts: list[str], **_: object) -> list[list[float]]:
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("injected Wikipedia embedding failure")
        return [[float(self.calls)] * self.dimensions for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        del query
        return [1.0] * self.dimensions


class _Reader:
    def __init__(self, articles: dict[str, tuple[str, str]]) -> None:
        self.articles = articles
        self.loads: list[str] = []

    def article_descriptors(self) -> tuple[WikipediaArticleDescriptor, ...]:
        return tuple(
            WikipediaArticleDescriptor(path=path, title=title)
            for path, (title, _html) in sorted(self.articles.items())
        )

    def get_article(self, path: str) -> WikipediaArticle:
        self.loads.append(path)
        title, html = self.articles[path]
        return WikipediaArticle(path=path, title=title, html=html)


class _BrokenEnumerationReader(_Reader):
    def article_descriptors(self) -> tuple[WikipediaArticleDescriptor, ...]:
        raise WikipediaZimImportError("corrupt Wikipedia directory")


class _BlockingReader(_Reader):
    def __init__(
        self,
        articles: dict[str, tuple[str, str]],
        entered: Event,
        release: Event,
    ) -> None:
        super().__init__(articles)
        self.entered = entered
        self.release = release

    def get_article(self, path: str) -> WikipediaArticle:
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise RuntimeError("test did not release the archive reader")
        return super().get_article(path)


@dataclass
class _Provider:
    checkpoint: str
    reader: _Reader
    cache_path: Path
    prepared_from: str | None = None
    cleanups: int = 0

    def prepare(self, previous_checkpoint: str | None) -> PreparedWikipediaSnapshot:
        self.prepared_from = previous_checkpoint
        return PreparedWikipediaSnapshot(
            checkpoint=self.checkpoint,
            reader=self.reader,
            retained_archive_path=self.cache_path,
            cleanup=self._cleanup,
        )

    def _cleanup(self) -> None:
        self.cleanups += 1


def _articles(
    *, changed: bool = False, include_ring: bool = True
) -> dict[str, tuple[str, str]]:
    articles = {
        "Zeta_widget_(fixture)": (
            "Zeta widget (fixture)",
            (
                "<p>A zeta widget has a composable fixture operation.</p>"
                "<h2>Definition</h2><p>The fixture key is "
                "<math><annotation encoding='application/x-tex'>e</annotation></math>."
                + (" The source changed." if changed else "")
                + "</p>"
            ),
        )
    }
    if include_ring:
        articles["Lambda_widget_(fixture)"] = (
            "Lambda widget (fixture)",
            "<p>A lambda widget has two fixture operations.</p>",
        )
    return articles


async def _admit(
    session_factory: async_sessionmaker[AsyncSession],
) -> tuple[UUID, int]:
    async with session_factory() as session:
        service = ExternalSourceSettingsService(session)
        await service.list()
        setting = await service.update(
            ExternalSourcePreferenceSource.WIKIPEDIA, enabled=True
        )
        token = await ExternalSourceSyncStateService(session).acquire_lease("wikipedia")
        assert token is not None
        await session.commit()
        return token, setting.preference_version


async def _documents(
    session_factory: async_sessionmaker[AsyncSession],
) -> dict[str, ExternalSourceDocument]:
    async with session_factory() as session:
        records = list(
            await session.scalars(
                select(ExternalSourceDocument)
                .where(ExternalSourceDocument.source == "wikipedia")
                .options(
                    selectinload(ExternalSourceDocument.sections),
                    selectinload(ExternalSourceDocument.chunks),
                )
            )
        )
        return {record.source_key: record for record in records}


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        database_url="sqlite+aiosqlite:///unused",
        pgvector_dimensions=3,
        embedding_batch_size=32,
        external_source_wikipedia_zim_path=tmp_path / "wikipedia.zim",
    )


def test_wikipedia_conversion_preserves_math_offsets_and_stable_identity() -> None:
    article = _articles(include_ring=False)["Zeta_widget_(fixture)"]

    first = wikipedia_article_to_document(
        "Zeta_widget_(fixture)", article[0], article[1]
    )
    second = wikipedia_article_to_document(
        "Zeta_widget_(fixture)", article[0], article[1]
    )

    assert "$e$" in first.markdown
    assert first.canonical_url == "https://en.wikipedia.org/wiki/Zeta_widget_(fixture)"
    assert [section.key for section in first.sections] == [
        section.key for section in second.sections
    ]
    for section in first.sections:
        assert (
            first.markdown[section.start_offset : section.end_offset] == section.content
        )


def test_wikipedia_conversion_flattens_nested_headings_without_duplicate_spans() -> (
    None
):
    document = wikipedia_article_to_document(
        "Nested",
        "Nested",
        "<p>Lead.</p><h2>Parent</h2><p>Parent text.</p>"
        "<h3>Child</h3><p>Child text with <math><mi>x</mi></math>.</p>",
    )

    assert [section.title for section in document.sections] == [
        "Introduction",
        "Parent",
        "Child",
    ]
    assert document.sections[2].heading_path == ("Parent", "Child")
    assert document.sections[2].parent_key == document.sections[1].key
    for previous, current in zip(document.sections, document.sections[1:]):
        assert previous.end_offset <= current.start_offset
    assert sum(len(section.content) for section in document.sections) <= len(
        document.markdown
    )


async def test_snapshot_import_skips_unchanged_conversion_and_embedding(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    first_runtime = _EmbeddingRuntime(3)
    first_provider = _Provider("checkpoint-1", _Reader(_articles()), tmp_path / "cache")
    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=first_runtime,
        snapshot_provider=first_provider,
    ).synchronize_admitted(lease_token=token, preference_version=version)

    assert set(await _documents(session_factory)) == {
        "Zeta_widget_(fixture)",
        "Lambda_widget_(fixture)",
    }
    assert first_runtime.calls == 2
    assert first_provider.cleanups == 1

    second_runtime = _EmbeddingRuntime(3)
    second_provider = _Provider(
        "checkpoint-2", _Reader(_articles()), tmp_path / "cache"
    )
    token, version = await _admit(session_factory)

    def conversion_would_be_repeated(*_args: object) -> None:
        raise AssertionError("unchanged Wikipedia content was converted again")

    monkeypatch.setattr(
        "app.external_sources.wikipedia_sync.wikipedia_article_to_document",
        conversion_would_be_repeated,
    )
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=second_runtime,
        snapshot_provider=second_provider,
    ).synchronize_admitted(lease_token=token, preference_version=version)

    assert second_runtime.calls == 0
    assert second_provider.prepared_from == "checkpoint-1"
    async with session_factory() as session:
        state = await session.get(ExternalSourceSyncState, "wikipedia")
        assert state is not None and state.upstream_commit == "checkpoint-2"


@pytest.mark.parametrize(
    ("setting_name", "replacement"),
    [
        ("external_source_chunk_soft_min_chars", 601),
        ("external_source_chunk_soft_max_chars", 9_999),
    ],
)
async def test_chunk_bound_change_republishes_wikipedia_articles_exactly_once(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setting_name: str,
    replacement: int,
) -> None:
    settings = _settings(tmp_path)

    async def synchronize_once(
        checkpoint: str,
        current_settings: Settings,
        runtime: _EmbeddingRuntime,
    ) -> None:
        token, version = await _admit(session_factory)
        await WikipediaExternalSourceSynchronizer(
            session_factory,
            settings=current_settings,
            embedding_runtime=runtime,
            snapshot_provider=_Provider(
                checkpoint, _Reader(_articles()), tmp_path / "cache"
            ),
        ).synchronize_admitted(lease_token=token, preference_version=version)

    baseline_runtime = _EmbeddingRuntime(3)
    await synchronize_once("checkpoint-1", settings, baseline_runtime)
    assert baseline_runtime.calls == 2

    changed_settings = settings.model_copy(update={setting_name: replacement})
    changed_runtime = _EmbeddingRuntime(3)
    await synchronize_once("checkpoint-2", changed_settings, changed_runtime)
    assert changed_runtime.calls == 2

    def expensive_work_would_be_repeated(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("fresh Wikipedia content was rebuilt again")

    monkeypatch.setattr(
        "app.external_sources.wikipedia_sync.wikipedia_article_to_document",
        expensive_work_would_be_repeated,
    )
    monkeypatch.setattr(
        "app.external_sources.wikipedia_sync.build_external_source_chunks",
        expensive_work_would_be_repeated,
    )
    retry_runtime = _EmbeddingRuntime(3)
    await synchronize_once("checkpoint-3", changed_settings, retry_runtime)
    assert retry_runtime.calls == 0


async def test_changed_article_replaces_one_document_and_removed_article_disappears(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(3),
        snapshot_provider=_Provider(
            "checkpoint-1", _Reader(_articles()), tmp_path / "cache"
        ),
    ).synchronize_admitted(lease_token=token, preference_version=version)
    original = await _documents(session_factory)
    original_group_id = original["Zeta_widget_(fixture)"].id
    article_id = "wikipedia:Zeta_widget_%28fixture%29"
    original_fetch = await fetch_external_source(
        session_factory=session_factory,
        article_id=article_id,
        section_id=None,
        cursor=None,
        navigation_cursor=None,
        max_chars=10_000,
    )
    assert "source changed" not in original_fetch.content

    runtime = _EmbeddingRuntime(3)
    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=runtime,
        snapshot_provider=_Provider(
            "checkpoint-2",
            _Reader(_articles(changed=True, include_ring=False)),
            tmp_path / "cache",
        ),
    ).synchronize_admitted(lease_token=token, preference_version=version)

    current = await _documents(session_factory)
    assert set(current) == {"Zeta_widget_(fixture)"}
    assert current["Zeta_widget_(fixture)"].id != original_group_id
    assert "source changed" in current["Zeta_widget_(fixture)"].markdown
    assert runtime.calls == 1
    changed_fetch = await fetch_external_source(
        session_factory=session_factory,
        article_id=article_id,
        section_id=None,
        cursor=None,
        navigation_cursor=None,
        max_chars=10_000,
    )
    assert changed_fetch.article_id == article_id
    assert "source changed" in changed_fetch.content


async def test_failed_run_retains_completed_documents_and_checkpoint_then_resumes(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    failing_runtime = _EmbeddingRuntime(3, fail_on_call=2)
    provider = _Provider("checkpoint-failed", _Reader(_articles()), tmp_path / "cache")
    token, version = await _admit(session_factory)

    with pytest.raises(RuntimeError, match="injected Wikipedia embedding failure"):
        await WikipediaExternalSourceSynchronizer(
            session_factory,
            settings=settings,
            embedding_runtime=failing_runtime,
            snapshot_provider=provider,
        ).synchronize_admitted(lease_token=token, preference_version=version)

    assert set(await _documents(session_factory)) == {"Lambda_widget_(fixture)"}
    assert provider.cleanups == 1
    async with session_factory() as session:
        state = await session.get(ExternalSourceSyncState, "wikipedia")
        assert state is not None
        assert state.upstream_commit is None
        assert state.status == "failed"

    retry_runtime = _EmbeddingRuntime(3)
    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=retry_runtime,
        snapshot_provider=_Provider(
            "checkpoint-failed", _Reader(_articles()), tmp_path / "cache"
        ),
    ).synchronize_admitted(lease_token=token, preference_version=version)

    assert set(await _documents(session_factory)) == {
        "Zeta_widget_(fixture)",
        "Lambda_widget_(fixture)",
    }
    assert retry_runtime.calls == 1


async def test_enumeration_failure_keeps_existing_rows_and_checkpoint(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(3),
        snapshot_provider=_Provider(
            "checkpoint-good", _Reader(_articles()), tmp_path / "cache"
        ),
    ).synchronize_admitted(lease_token=token, preference_version=version)

    token, version = await _admit(session_factory)
    broken = _Provider(
        "checkpoint-corrupt",
        _BrokenEnumerationReader({}),
        tmp_path / "cache",
    )
    with pytest.raises(WikipediaZimImportError, match="corrupt Wikipedia directory"):
        await WikipediaExternalSourceSynchronizer(
            session_factory,
            settings=settings,
            embedding_runtime=_EmbeddingRuntime(3),
            snapshot_provider=broken,
        ).synchronize_admitted(lease_token=token, preference_version=version)

    assert set(await _documents(session_factory)) == {
        "Zeta_widget_(fixture)",
        "Lambda_widget_(fixture)",
    }
    assert broken.cleanups == 1
    async with session_factory() as session:
        state = await session.get(ExternalSourceSyncState, "wikipedia")
        assert state is not None
        assert state.upstream_commit == "checkpoint-good"
        assert state.status == "failed"


async def test_cancellation_after_document_cleans_staging_and_resumes_incrementally(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    provider = _Provider(
        "checkpoint-cancelled", _Reader(_articles()), tmp_path / "cache"
    )
    token, version = await _admit(session_factory)

    def cancel_after_first(_source_key: str) -> None:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await WikipediaExternalSourceSynchronizer(
            session_factory,
            settings=settings,
            embedding_runtime=_EmbeddingRuntime(3),
            snapshot_provider=provider,
            after_document=cancel_after_first,
        ).synchronize_admitted(lease_token=token, preference_version=version)

    assert set(await _documents(session_factory)) == {"Lambda_widget_(fixture)"}
    assert provider.cleanups == 1
    async with session_factory() as session:
        state = await session.get(ExternalSourceSyncState, "wikipedia")
        assert state is not None and state.upstream_commit is None

    retry_runtime = _EmbeddingRuntime(3)
    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=retry_runtime,
        snapshot_provider=_Provider(
            "checkpoint-cancelled", _Reader(_articles()), tmp_path / "cache"
        ),
    ).synchronize_admitted(lease_token=token, preference_version=version)
    assert retry_runtime.calls == 1


async def test_cancellation_rejoins_archive_read_before_unlinking_real_candidate(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    candidate = tmp_path / ".wikipedia.zim.candidate.fixture.zim"
    candidate.write_bytes(b"verified candidate")
    entered, release = Event(), Event()
    reader = _BlockingReader(_articles(include_ring=False), entered, release)

    class StagedProvider:
        def prepare(self, previous_checkpoint: str | None) -> PreparedWikipediaSnapshot:
            del previous_checkpoint
            return PreparedWikipediaSnapshot(
                checkpoint="checkpoint-cancelled-read",
                reader=reader,
                retained_archive_path=candidate,
                cleanup=lambda: candidate.unlink(missing_ok=True),
            )

    token, version = await _admit(session_factory)
    task = asyncio.create_task(
        WikipediaExternalSourceSynchronizer(
            session_factory,
            settings=settings,
            embedding_runtime=_EmbeddingRuntime(3),
            snapshot_provider=StagedProvider(),
        ).synchronize_admitted(lease_token=token, preference_version=version)
    )
    assert await asyncio.to_thread(entered.wait, 2)

    task.cancel()
    await asyncio.sleep(0)
    assert candidate.exists()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not candidate.exists()


async def test_imported_wikipedia_exact_title_search_and_fetch_use_postgres_rows(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    runtime = _EmbeddingRuntime(3)
    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=runtime,
        snapshot_provider=_Provider(
            "checkpoint-e2e",
            _Reader(_articles(include_ring=False)),
            tmp_path / "cache",
        ),
    ).synchronize_admitted(lease_token=token, preference_version=version)
    monkeypatch.setattr(
        "app.external_sources.retrieval._is_postgresql_session", lambda _session: True
    )

    response = await search_external_sources(
        session_factory=session_factory,
        query="Zeta widget (fixture)",
        sources=("wikipedia",),
        limit_per_source=1,
        settings=settings,
        embedding_runtime=runtime,
    )

    result = response.groups[0].results[0]
    assert result.article_id == "wikipedia:Zeta_widget_%28fixture%29"
    fetched = await fetch_external_source(
        session_factory=session_factory,
        article_id=result.article_id,
        section_id=None,
        cursor=None,
        navigation_cursor=None,
        max_chars=10_000,
    )
    assert response.groups[0].source == "wikipedia"
    assert "composable fixture operation" in result.chunk
    assert "$e$" in fetched.content
    assert fetched.evidence.source == "wikipedia"
    assert fetched.evidence.article_id == result.article_id
