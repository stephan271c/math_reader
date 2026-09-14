from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event
from uuid import UUID

import pytest
from billiard.exceptions import SoftTimeLimitExceeded
import app.external_sources.indexing as indexing_module
import app.external_sources.wikipedia as wikipedia_module
from app.core.config import Settings
from app.external_sources.background_sync import ExternalSourceSyncStateService
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.citations import ExternalSourceCitationRefAllocator
from app.external_sources.models import (
    ExternalSourceDocument,
    ExternalSourceSearchChunk,
    ExternalSourcePreferenceSource,
    ExternalSourceSyncState,
)
from app.external_sources.parsing import parse_nlab_document
from app.external_sources.repository import ExternalSourceRepository
from app.external_sources.service import (
    fetch_external_source,
    search_external_sources,
)
from app.external_sources.wikipedia_sync import (
    WikipediaExternalSourceSynchronizer,
    wikipedia_article_to_document,
)
from app.external_sources.wikipedia_zim import (
    KiwixWikipediaSnapshotProvider,
    PreparedWikipediaSnapshot,
    WikipediaArticle,
    WikipediaArticleDescriptor,
    WikipediaZimImportError,
)
from app.settings.external_sources import ExternalSourceSettingsService
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload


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
                    selectinload(ExternalSourceDocument.reference_edges),
                )
            )
        )
        return {record.source_key: record for record in records}


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://test:test@127.0.0.1:1/unused_test",
        pgvector_dimensions=1024,
        embedding_batch_size=32,
        external_source_wikipedia_zim_path=tmp_path / "wikipedia.zim",
    )


def test_synchronizer_uses_kiwix_archive_provider_by_default(
    tmp_path: Path,
) -> None:
    synchronizer = WikipediaExternalSourceSynchronizer(
        async_sessionmaker(),
        settings=_settings(tmp_path),
        embedding_runtime=_EmbeddingRuntime(1024),
    )

    assert isinstance(synchronizer.snapshot_provider, KiwixWikipediaSnapshotProvider)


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


async def test_snapshot_import_skips_unchanged_embedding_after_identity_pass(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    first_runtime = _EmbeddingRuntime(1024)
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

    second_runtime = _EmbeddingRuntime(1024)
    second_provider = _Provider(
        "checkpoint-2", _Reader(_articles()), tmp_path / "cache"
    )
    token, version = await _admit(session_factory)

    conversion_calls = 0
    convert = wikipedia_article_to_document

    def record_conversion(path: str, title: str, html: str):
        nonlocal conversion_calls
        conversion_calls += 1
        return convert(path, title, html)

    monkeypatch.setattr(
        "app.external_sources.wikipedia_sync.wikipedia_article_to_document",
        record_conversion,
    )
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=second_runtime,
        snapshot_provider=second_provider,
    ).synchronize_admitted(lease_token=token, preference_version=version)

    assert second_runtime.calls == 0
    # One pass builds the complete snapshot catalog; the second resolves each
    # document's projection before deciding whether embedding is necessary.
    assert conversion_calls == 4
    assert second_provider.prepared_from == "checkpoint-1"
    async with session_factory() as session:
        state = await session.get(ExternalSourceSyncState, "wikipedia")
        assert state is not None and state.upstream_commit == "checkpoint-2"


@pytest.mark.parametrize("link_prefix", ["/wiki/", "./", ""])
async def test_snapshot_two_pass_resolves_wikipedia_section_fragments(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    link_prefix: str,
) -> None:
    articles = {
        "Source": (
            "Source",
            f'<p>See <a href="{link_prefix}Target#Definition">the definition</a> and '
            f'<a href="{link_prefix}Absent#Definition">an absent page</a>.</p>',
        ),
        "Target": (
            "Target",
            "<p>Target lead.</p><h2>Definition</h2><p>Target definition.</p>",
        ),
    }
    target_title, target_html = articles["Target"]
    legacy_target = wikipedia_article_to_document("Target", target_title, target_html)
    legacy_target = replace(
        legacy_target,
        sections=tuple(
            replace(section, key="legacy-definition")
            if section.title == "Definition"
            else section
            for section in legacy_target.sections
        ),
    )
    legacy_chunks = build_external_source_chunks(legacy_target)
    async with session_factory() as session, session.begin():
        legacy_record = await ExternalSourceRepository(session).replace_document(
            legacy_target,
            legacy_chunks,
            embeddings=tuple((999.0,) * 1024 for _ in legacy_chunks),
        )

    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=_settings(tmp_path),
        embedding_runtime=_EmbeddingRuntime(1024),
        snapshot_provider=_Provider(
            "checkpoint-fragments", _Reader(articles), tmp_path / "cache"
        ),
    ).synchronize_admitted(lease_token=token, preference_version=version)

    async with session_factory() as session:
        source = await session.scalar(
            select(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source == "wikipedia",
                ExternalSourceDocument.source_key == "Source",
            )
            .options(selectinload(ExternalSourceDocument.reference_edges))
        )
        target = await session.scalar(
            select(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source == "wikipedia",
                ExternalSourceDocument.source_key == "Target",
            )
            .options(
                selectinload(ExternalSourceDocument.sections),
                selectinload(ExternalSourceDocument.chunks),
            )
        )
        assert source is not None and target is not None
        assert target.id == legacy_record.id
        assert all(chunk.embedding[0] != 999.0 for chunk in target.chunks)
        definition = next(
            section for section in target.sections if section.title == "Definition"
        )
        assert definition.section_key != "legacy-definition"
        assert len(source.reference_edges) == 1
        assert source.reference_edges[0].target_source_key == "Target"
        assert source.reference_edges[0].target_section_key == definition.section_key


@pytest.mark.parametrize(
    ("setting_name", "replacement"),
    [
        ("external_source_chunk_soft_min_chars", 601),
        ("external_source_chunk_soft_max_chars", 9_999),
        ("EXTERNAL_SOURCE_CHUNKER_VERSION", "external-source-chunker-next"),
    ],
)
async def test_chunk_policy_change_republishes_same_wikipedia_snapshot_exactly_once(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setting_name: str,
    replacement: int | str,
) -> None:
    settings = _settings(tmp_path)

    async def synchronize_once(
        current_settings: Settings,
        runtime: _EmbeddingRuntime,
    ) -> None:
        token, version = await _admit(session_factory)
        await WikipediaExternalSourceSynchronizer(
            session_factory,
            settings=current_settings,
            embedding_runtime=runtime,
            snapshot_provider=_Provider(
                "checkpoint-1", _Reader(_articles()), tmp_path / "cache"
            ),
        ).synchronize_admitted(lease_token=token, preference_version=version)

    baseline_runtime = _EmbeddingRuntime(1024)
    await synchronize_once(settings, baseline_runtime)
    assert baseline_runtime.calls == 2
    original = await _documents(session_factory)

    if setting_name == "EXTERNAL_SOURCE_CHUNKER_VERSION":
        monkeypatch.setattr(indexing_module, setting_name, replacement)
        changed_settings = settings
    else:
        changed_settings = settings.model_copy(update={setting_name: replacement})
    changed_runtime = _EmbeddingRuntime(1024)
    await synchronize_once(changed_settings, changed_runtime)
    # These policy revisions do not change this fixture's model-visible chunks.
    assert changed_runtime.calls == 0
    refreshed = await _documents(session_factory)
    for source_key, record in refreshed.items():
        previous = original[source_key]
        assert record.id == previous.id
        assert record.markdown == previous.markdown
        assert record.canonical_url == previous.canonical_url
        assert record.index_fingerprint != previous.index_fingerprint
        assert {section.section_key for section in record.sections} == {
            section.section_key for section in previous.sections
        }
        assert all(chunk.embedding is not None for chunk in record.chunks)
        assert [list(chunk.embedding) for chunk in record.chunks] == [
            list(chunk.embedding) for chunk in previous.chunks
        ]

    def expensive_work_would_be_repeated(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("fresh Wikipedia content was rebuilt again")

    monkeypatch.setattr(
        "app.external_sources.wikipedia_sync.build_external_source_chunks",
        expensive_work_would_be_repeated,
    )
    retry_runtime = _EmbeddingRuntime(1024)
    await synchronize_once(changed_settings, retry_runtime)
    assert retry_runtime.calls == 0
    async with session_factory() as session:
        state = await session.get(ExternalSourceSyncState, "wikipedia")
        assert state is not None
        assert state.upstream_commit == "checkpoint-1"
        assert (
            state.completed_index_fingerprint
            == next(iter(refreshed.values())).index_fingerprint
        )


async def test_changed_article_replaces_one_document_and_removed_article_disappears(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(1024),
        snapshot_provider=_Provider(
            "checkpoint-1", _Reader(_articles()), tmp_path / "cache"
        ),
    ).synchronize_admitted(lease_token=token, preference_version=version)
    original = await _documents(session_factory)
    original_group_id = original["Zeta_widget_(fixture)"].id
    original_fetch = await fetch_external_source(
        session_factory=session_factory,
        source="wikipedia",
        reference="Zeta_widget_(fixture)",
    )
    assert "source changed" not in original_fetch.text

    runtime = _EmbeddingRuntime(1024)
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
    assert current["Zeta_widget_(fixture)"].id == original_group_id
    assert "source changed" in current["Zeta_widget_(fixture)"].markdown
    assert runtime.calls == 1
    changed_fetch = await fetch_external_source(
        session_factory=session_factory,
        source="wikipedia",
        reference="Zeta_widget_(fixture)",
    )
    assert changed_fetch.title == "Zeta widget (fixture)"
    assert "source changed" in changed_fetch.text


async def test_failed_run_retains_completed_documents_and_checkpoint_then_resumes(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    failing_runtime = _EmbeddingRuntime(1024, fail_on_call=2)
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
        assert state.last_error_code == "wikipedia_sync_failed"

    retry_runtime = _EmbeddingRuntime(1024)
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


@pytest.mark.parametrize("pipeline_changed", [False, True])
@pytest.mark.parametrize(
    "interruption", [asyncio.CancelledError, SoftTimeLimitExceeded]
)
async def test_interrupted_snapshot_reconciles_latest_reversions_and_reuses_vectors(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_changed: bool,
    interruption: type[BaseException],
) -> None:
    settings = _settings(tmp_path)
    initial = {
        "A_Target": ("Target", "<p>Original target.</p>"),
        "B_Edit": ("Edit", "<p>Original edit.</p>"),
        "D_Restored": ("Restored", "<p>Restore this deleted article.</p>"),
        "E_Rename": ("Renamed", "<p>Keep this article at its new path.</p>"),
        "M_Keep": ("Keep", "<p>Original retained article.</p>"),
        "Z_Source": ("Source", '<p>See <a href="/wiki/A_Target">the target</a>.</p>'),
    }

    async def synchronize(checkpoint, articles, runtime):
        token, version = await _admit(session_factory)
        await WikipediaExternalSourceSynchronizer(
            session_factory,
            settings=settings,
            embedding_runtime=runtime,
            snapshot_provider=_Provider(
                checkpoint, _Reader(articles), tmp_path / "cache"
            ),
        ).synchronize_admitted(lease_token=token, preference_version=version)

    await synchronize("snapshot-A", initial, _EmbeddingRuntime(1024))
    original = await _documents(session_factory)
    intermediate = {
        **initial,
        "A_Target": ("Intermediate target", "<p>Intermediate target text.</p>"),
        "B_Edit": ("Edit", "<p>Intermediate edit.</p>"),
        "C_Added": ("Temporary", "<p>Only exists in B.</p>"),
        "F_Rename": initial["E_Rename"],
        "M_Keep": ("Keep", "<p>Retain this already embedded change.</p>"),
    }
    del intermediate["D_Restored"], intermediate["E_Rename"]
    publish_removal = WikipediaExternalSourceSynchronizer._publish_removal

    async def interrupt_after_removal(self, source_key, **kwargs):
        await publish_removal(self, source_key, **kwargs)
        if source_key == "D_Restored":
            raise interruption

    with monkeypatch.context() as patch:
        patch.setattr(
            WikipediaExternalSourceSynchronizer,
            "_publish_removal",
            interrupt_after_removal,
        )
        with pytest.raises(interruption):
            await synchronize("snapshot-B", intermediate, _EmbeddingRuntime(1024))
    partial = await _documents(session_factory)
    assert partial["A_Target"].title == "Intermediate target"
    assert "C_Added" in partial and "D_Restored" not in partial
    assert "F_Rename" in partial
    assert "reference: Intermediate target" in partial["Z_Source"].chunks[0].model_text
    async with session_factory() as session:
        state = await session.get(ExternalSourceSyncState, "wikipedia")
        assert state is not None and state.reconciliation_incomplete
        assert state.upstream_commit == "snapshot-A"
        assert state.last_error_code == "interrupted"

    latest = {
        **initial,
        "F_Rename": initial["E_Rename"],
        "M_Keep": intermediate["M_Keep"],
    }
    del latest["E_Rename"]
    if pipeline_changed:
        monkeypatch.setattr(
            wikipedia_module, "WIKIPEDIA_PROJECTION_VERSION", "next-parser"
        )
    runtime = _EmbeddingRuntime(1024)
    await synchronize("snapshot-C", latest, runtime)
    current = await _documents(session_factory)
    assert set(current) == set(latest)
    assert runtime.calls == 4
    for key in ("A_Target", "B_Edit", "Z_Source"):
        assert current[key].id == original[key].id
        assert current[key].markdown == original[key].markdown
    for key in ("F_Rename", "M_Keep"):
        assert current[key].id == partial[key].id
        assert current[key].chunks[0].id == partial[key].chunks[0].id
        assert list(current[key].chunks[0].embedding) == list(
            partial[key].chunks[0].embedding
        )
    assert "reference: Target" in current["Z_Source"].chunks[0].model_text
    async with session_factory() as session:
        assert not await ExternalSourceRepository(session).projection_stale_documents(
            "wikipedia"
        )
        state = await session.get(ExternalSourceSyncState, "wikipedia")
        assert state is not None and not state.reconciliation_incomplete
        assert state.upstream_commit == "snapshot-C"
        assert (
            state.completed_index_fingerprint
            == indexing_module.wikipedia_index_fingerprint(settings)
        )


async def test_interrupted_target_rename_repairs_referencing_document_on_retry(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    initial_articles = {
        "A_Target": ("Target", "<p>Target text.</p>"),
        "M_Unrelated": ("Unrelated", "<p>Unrelated text.</p>"),
        "Z_Source": (
            "Source",
            '<p>See <a href="/wiki/A_Target">the target</a>.</p>',
        ),
    }
    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(1024),
        snapshot_provider=_Provider(
            "checkpoint-initial",
            _Reader(initial_articles),
            tmp_path / "cache",
        ),
    ).synchronize_admitted(lease_token=token, preference_version=version)
    initial = await _documents(session_factory)
    unrelated_id = initial["M_Unrelated"].id

    renamed_articles = {
        **initial_articles,
        "A_Target": ("Renamed target", "<p>Target text.</p>"),
    }
    token, version = await _admit(session_factory)
    with pytest.raises(RuntimeError, match="injected Wikipedia embedding failure"):
        await WikipediaExternalSourceSynchronizer(
            session_factory,
            settings=settings,
            embedding_runtime=_EmbeddingRuntime(1024, fail_on_call=1),
            snapshot_provider=_Provider(
                "checkpoint-renamed",
                _Reader(renamed_articles),
                tmp_path / "cache",
            ),
        ).synchronize_admitted(lease_token=token, preference_version=version)

    interrupted = await _documents(session_factory)
    assert interrupted["A_Target"].title == "Renamed target"
    assert interrupted["M_Unrelated"].id == unrelated_id
    assert "reference: Target" in interrupted["Z_Source"].chunks[0].model_text

    retry_runtime = _EmbeddingRuntime(1024)
    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=retry_runtime,
        snapshot_provider=_Provider(
            "checkpoint-renamed",
            _Reader(renamed_articles),
            tmp_path / "cache",
        ),
    ).synchronize_admitted(lease_token=token, preference_version=version)

    repaired = await _documents(session_factory)
    assert retry_runtime.calls == 1
    assert repaired["M_Unrelated"].id == unrelated_id
    assert "reference: Renamed target" in repaired["Z_Source"].chunks[0].model_text


async def test_target_section_identity_change_rebuilds_only_affected_documents(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    initial_articles = {
        "A_Target": (
            "Target",
            "<p>Lead.</p><h2>Part</h2><p>Target part.</p>",
        ),
        "M_Unrelated": ("Unrelated", "<p>Unrelated text.</p>"),
        "Z_Source": (
            "Source",
            '<p>See <a href="/wiki/A_Target#Part">the part</a>.</p>',
        ),
    }
    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(1024),
        snapshot_provider=_Provider(
            "checkpoint-section-initial",
            _Reader(initial_articles),
            tmp_path / "cache",
        ),
    ).synchronize_admitted(lease_token=token, preference_version=version)
    initial = await _documents(session_factory)
    unrelated_id = initial["M_Unrelated"].id
    initial_references = [
        (edge.target_source_key, edge.target_section_key)
        for edge in initial["Z_Source"].reference_edges
    ]

    changed_articles = {
        **initial_articles,
        "A_Target": (
            "Target",
            "<p>Lead.</p><h2>Earlier</h2><p>Earlier text.</p>"
            "<h2>Part</h2><p>Target part.</p>",
        ),
    }
    runtime = _EmbeddingRuntime(1024)
    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=runtime,
        snapshot_provider=_Provider(
            "checkpoint-section-changed",
            _Reader(changed_articles),
            tmp_path / "cache",
        ),
    ).synchronize_admitted(lease_token=token, preference_version=version)

    changed = await _documents(session_factory)
    assert runtime.calls == 1
    assert changed["M_Unrelated"].id == unrelated_id
    assert list(changed["Z_Source"].chunks[0].embedding) == list(
        initial["Z_Source"].chunks[0].embedding
    )
    assert [
        (edge.target_source_key, edge.target_section_key)
        for edge in changed["Z_Source"].reference_edges
    ] != initial_references


async def test_same_snapshot_reads_only_projection_stale_wikipedia_article(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    target = parse_nlab_document(
        "pages/target/content.md", "Target text.\n", title="Target"
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            target, build_external_source_chunks(target)
        )
    articles = {
        "Source": (
            "Source",
            '<p>See <a href="https://ncatlab.org/nlab/show/Target">target</a>.</p>',
        ),
        "Unrelated": ("Unrelated", "<p>Unrelated.</p>"),
    }
    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(1024),
        snapshot_provider=_Provider(
            "checkpoint-targeted", _Reader(articles), tmp_path / "cache"
        ),
    ).synchronize_admitted(lease_token=token, preference_version=version)
    initial = await _documents(session_factory)
    unrelated_id = initial["Unrelated"].id

    renamed = parse_nlab_document(
        "pages/target/content.md", "Target text.\n", title="Renamed target"
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            renamed, build_external_source_chunks(renamed)
        )

    reader = _BrokenEnumerationReader(articles)
    runtime = _EmbeddingRuntime(1024)
    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=runtime,
        snapshot_provider=_Provider("checkpoint-targeted", reader, tmp_path / "cache"),
    ).synchronize_admitted(lease_token=token, preference_version=version)
    assert reader.loads == ["Source"]
    assert runtime.calls == 0
    changed = await _documents(session_factory)
    assert changed["Unrelated"].id == unrelated_id
    assert "reference: Target" not in changed["Source"].chunks[0].model_text
    assert not changed["Source"].reference_edges
    assert list(changed["Source"].chunks[0].embedding) == list(
        initial["Source"].chunks[0].embedding
    )

    reader.loads.clear()
    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(1024),
        snapshot_provider=_Provider("checkpoint-targeted", reader, tmp_path / "cache"),
    ).synchronize_admitted(lease_token=token, preference_version=version)
    assert reader.loads == []


async def test_enumeration_failure_keeps_existing_rows_and_checkpoint(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(1024),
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
            embedding_runtime=_EmbeddingRuntime(1024),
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
        assert state.last_error_code == "wikipedia_sync_failed"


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
            embedding_runtime=_EmbeddingRuntime(1024),
            snapshot_provider=provider,
            after_document=cancel_after_first,
        ).synchronize_admitted(lease_token=token, preference_version=version)

    assert set(await _documents(session_factory)) == {"Lambda_widget_(fixture)"}
    assert provider.cleanups == 1
    async with session_factory() as session:
        state = await session.get(ExternalSourceSyncState, "wikipedia")
        assert state is not None and state.upstream_commit is None

    retry_runtime = _EmbeddingRuntime(1024)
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
            embedding_runtime=_EmbeddingRuntime(1024),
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
) -> None:
    settings = _settings(tmp_path)
    refs = ExternalSourceCitationRefAllocator()
    runtime = _EmbeddingRuntime(1024)
    token, version = await _admit(session_factory)
    await WikipediaExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=runtime,
        snapshot_provider=_Provider(
            "checkpoint-postgres",
            _Reader(_articles(include_ring=False)),
            tmp_path / "cache",
        ),
    ).synchronize_admitted(lease_token=token, preference_version=version)

    response = await search_external_sources(
        session_factory=session_factory,
        query="Zeta widget (fixture)",
        sources=("wikipedia",),
        limit_per_source=1,
        source_ref_allocator=refs,
        settings=settings,
        embedding_runtime=runtime,
    )

    result = response.groups[0].results[0]
    assert result.reference.source == "wikipedia"
    fetched = await fetch_external_source(
        session_factory=session_factory,
        source=result.reference.source,
        reference=result.reference.reference,
        start_line=result.reference.start_line,
        source_ref_allocator=refs,
    )
    assert response.groups[0].source == "wikipedia"
    assert "composable fixture operation" in result.text
    assert "$e$" in fetched.text
    assert fetched.evidence.source == "wikipedia"
    assert fetched.evidence.article_id == "wikipedia:Zeta_widget_%28fixture%29"

    assert result.source_ref == "ext_001"
    assert fetched.source_ref == "ext_002"
    assert fetched.evidence.source_ref == "ext_002"
    assert fetched.evidence.end_offset - fetched.evidence.start_offset == len(
        fetched.evidence.canonical_text
    )

    # Source reading remains citable when the selected span has no indexed chunk.
    async with session_factory() as session, session.begin():
        await session.execute(
            delete(ExternalSourceSearchChunk).where(
                ExternalSourceSearchChunk.document_id.in_(
                    select(ExternalSourceDocument.id).where(
                        ExternalSourceDocument.source == "wikipedia"
                    )
                )
            )
        )
    unindexed = await fetch_external_source(
        session_factory=session_factory,
        source="wikipedia",
        reference=result.reference.reference,
        start_line=1,
        source_ref_allocator=refs,
    )
    assert unindexed.source_ref == "ext_003"
    assert "$e$" in unindexed.evidence.display_markdown
