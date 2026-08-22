from __future__ import annotations

import asyncio
from pathlib import Path
import subprocess
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.external_sources.catalog import stored_reference_catalog
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.models import ExternalSource, ExternalSourceDocument
from app.external_sources.parsing import parse_nlab_document, parse_stacks_document
from app.external_sources.repository import ExternalSourceRepository
import app.external_sources.sync as sync_module
from app.external_sources.sync import (
    ExternalSourceGitSpec,
    ExternalSourceSynchronizer,
    ExternalSourceSyncResult,
    GitExternalSourceWorkspace,
    _owned_stacks_tags,
    _parse_stacks_tags,
    _stacks_tags_for_source,
)
from app.external_sources.references import (
    ExternalSourceReferenceCatalog,
    resolve_document_links,
)
from app.external_sources.wikipedia_sync import wikipedia_article_to_document


class _EmbeddingRuntime:
    def __init__(self, dimensions: int = 3) -> None:
        self.dimensions = dimensions
        self.calls = 0
        self.texts: list[str] = []

    def embed_texts(self, texts: list[str], **_: object) -> list[list[float]]:
        self.calls += 1
        self.texts.extend(texts)
        return [[1.0] * self.dimensions for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        del query
        return [1.0] * self.dimensions


def test_synchronizer_requires_an_embedding_runtime() -> None:
    with pytest.raises(TypeError, match="embedding_runtime"):
        ExternalSourceSynchronizer(  # type: ignore[call-arg]
            None,  # type: ignore[arg-type]
            settings=Settings(_env_file=None),
        )


async def test_same_source_syncs_serialize_the_mutable_checkout(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        database_url="sqlite+aiosqlite:///unused",
        external_source_corpora_dir=tmp_path,
        pgvector_dimensions=3,
    )
    synchronizers = (
        ExternalSourceSynchronizer(
            session_factory,
            settings=settings,
            embedding_runtime=_EmbeddingRuntime(),
        ),
        ExternalSourceSynchronizer(
            session_factory,
            settings=settings,
            embedding_runtime=_EmbeddingRuntime(),
        ),
    )
    active = 0
    maximum_active = 0

    async def fake_locked(
        self: ExternalSourceSynchronizer,
        source: ExternalSource,
        *,
        lease_token: object,
        preference_version: int,
        force_rebuild: bool,
    ) -> ExternalSourceSyncResult:
        nonlocal active, maximum_active
        del self, lease_token, preference_version, force_rebuild
        active += 1
        maximum_active = max(maximum_active, active)
        await asyncio.sleep(0)
        active -= 1
        return ExternalSourceSyncResult(source, None, "a" * 40, 0, 0)

    monkeypatch.setattr(
        ExternalSourceSynchronizer,
        "_synchronize_admitted_locked",
        fake_locked,
    )

    await asyncio.gather(
        *(
            synchronizer.synchronize_admitted(
                ExternalSource.NLAB,
                lease_token=uuid4(),
                preference_version=1,
            )
            for synchronizer in synchronizers
        )
    )

    assert maximum_active == 1


def test_workspace_enumerates_one_complete_checkout_and_reads_files_locally(
    tmp_path: Path,
) -> None:
    previous, current = "a" * 40, "b" * 40
    calls: list[tuple[str, ...]] = []

    def run(arguments: tuple[str, ...], *, cwd: Path | None, timeout: float) -> str:
        del cwd, timeout
        calls.append(arguments)
        command = arguments[1:]
        if command == ("rev-parse", "FETCH_HEAD"):
            return current
        if command[:3] == ("ls-tree", "-r", "--name-only"):
            return (
                "pages/1/content.md\npages/1/name\n"
                "pages/2/content.md\npages/2/name\nREADME\n"
            )
        if command[:1] in {("cat-file",), ("diff",)}:
            raise AssertionError("canonical preparation must not inspect an old tree")
        if command == ("fetch", "--depth=1", "origin", previous):
            raise AssertionError("canonical preparation must not fetch an old object")
        return ""

    workspace_path = tmp_path / "nlab"
    (workspace_path / ".git").mkdir(parents=True)
    (workspace_path / "pages/1").mkdir(parents=True)
    (workspace_path / "pages/2").mkdir(parents=True)
    (workspace_path / "pages/1/content.md").write_text("First", encoding="utf-8")
    (workspace_path / "pages/1/name").write_text("First page", encoding="utf-8")
    (workspace_path / "pages/2/content.md").write_text("Second", encoding="utf-8")
    (workspace_path / "pages/2/name").write_text("Second page", encoding="utf-8")
    workspace = GitExternalSourceWorkspace(
        root=tmp_path,
        spec=ExternalSourceGitSpec(ExternalSource.NLAB, "unused", "main"),
        timeout_seconds=1,
        command_runner=run,
    )

    plan = workspace.prepare(previous)

    assert plan.previous_commit == previous
    assert plan.current_commit == current
    assert plan.changed_source_keys == (
        "pages/1/content.md",
        "pages/2/content.md",
    )
    assert plan.rebuild is False
    assert workspace.read_blob(current, "pages/1/content.md") == "First"
    assert workspace.read_blob(current, "pages/2/name") == "Second page"
    assert ("git", "fetch", "--prune", "--depth=1", "origin", "main") in calls
    assert ("git", "checkout", "--detach", "--force", current) in calls
    assert not any(call[1:2] == ("show",) for call in calls)


def test_stacks_workspace_enumerates_all_tex_sources_and_loads_tags(
    tmp_path: Path,
) -> None:
    current = "b" * 40

    def run(arguments: tuple[str, ...], *, cwd: Path | None, timeout: float) -> str:
        del cwd, timeout
        command = arguments[1:]
        if command == ("rev-parse", "FETCH_HEAD"):
            return current
        if command[:3] == ("ls-tree", "-r", "--name-only"):
            return "schemes.tex\nmore.tex\nREADME\ntags/tags\n"
        return ""

    workspace_path = tmp_path / "stacks"
    (workspace_path / ".git").mkdir(parents=True)
    (workspace_path / "tags").mkdir()
    (workspace_path / "tags/tags").write_text(
        "Z1AB,fixture-schemes-lemma-separated\n", encoding="utf-8"
    )
    workspace = GitExternalSourceWorkspace(
        root=tmp_path,
        spec=ExternalSourceGitSpec(ExternalSource.STACKS, "unused", "master"),
        timeout_seconds=1,
        command_runner=run,
    )

    plan = workspace.prepare("a" * 40, rebuild=True)

    assert plan.changed_source_keys == ("fixture-schemes.tex", "more.tex")
    assert plan.stacks_tags == {"fixture-schemes-lemma-separated": "Z1AB"}
    assert plan.rebuild is True


def test_stacks_tag_manifest_accepts_both_common_orientations() -> None:
    assert _parse_stacks_tags("Z1AB lemma-map\nlemma-other: Z2CD\n") == {
        "lemma-map": "Z1AB",
        "lemma-other": "Z2CD",
    }
    owned = _owned_stacks_tags(
        {
            "fixture-schemes-lemma-separated": "Z1AB",
            "fixture-algebra-lemma-unrelated": "Z2CD",
            "fixture-spaces-duality-lemma-pairing": "Z3EF",
        },
        (
            "fixture-schemes.tex",
            "fixture-algebra.tex",
            "fixture-spaces.tex",
            "fixture-spaces-duality.tex",
        ),
    )
    assert _stacks_tags_for_source(owned, "fixture-schemes.tex") == {
        "fixture-schemes-lemma-separated": "Z1AB",
        "lemma-separated": "Z1AB",
    }
    assert _stacks_tags_for_source(owned, "fixture-spaces.tex") == {}
    assert _stacks_tags_for_source(owned, "fixture-spaces-duality.tex") == {
        "fixture-spaces-duality-lemma-pairing": "Z3EF",
        "lemma-pairing": "Z3EF",
    }


def _git(repository: Path, *arguments: str) -> str:
    result = subprocess.run(
        ("git", *arguments),
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


@pytest.mark.toolchain
async def test_manual_sync_uses_canonical_embedded_document_path(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "--initial-branch=main")
    _git(upstream, "config", "user.email", "reference-test@example.invalid")
    _git(upstream, "config", "user.name", "Reference Test")
    for page_id, title in (("1", "First page"), ("2", "Second page")):
        page = upstream / "pages" / page_id
        page.mkdir(parents=True)
        (page / "name").write_text(title, encoding="utf-8")
        (page / "content.md").write_text(
            f"# {title}\n\nLocal checked-out content for {title}.\n",
            encoding="utf-8",
        )
    _git(upstream, "add", "pages")
    _git(upstream, "commit", "-m", "Add local corpus")
    expected_commit = _git(upstream, "rev-parse", "HEAD")

    settings = Settings(
        _env_file=None,
        database_url="sqlite+aiosqlite:///unused",
        external_source_corpora_dir=tmp_path / "workspaces",
        external_source_nlab_repository_url=upstream.as_uri(),
        external_source_nlab_branch="main",
        pgvector_dimensions=3,
    )
    parsed_source_keys: list[str] = []
    parse_external_source_file = sync_module.parse_external_source_file

    def record_parse(source: str, source_key: str, raw_source: str, **kwargs):
        parsed_source_keys.append(source_key)
        return parse_external_source_file(source, source_key, raw_source, **kwargs)

    monkeypatch.setattr(sync_module, "parse_external_source_file", record_parse)
    progress = []
    runtime = _EmbeddingRuntime()
    catalog_builds = 0
    fingerprint_calls = 0
    resolution_calls = 0
    projection_hash_calls = 0
    add_incoming_identities = (
        ExternalSourceSynchronizer._add_incoming_reference_identities
    )
    embedding_fingerprint = sync_module.external_source_embedding_fingerprint
    resolve_links = sync_module.resolve_document_links
    projection_fingerprint = sync_module.resolved_projection_fingerprint

    def record_catalog_build(*args, **kwargs):
        nonlocal catalog_builds
        catalog_builds += 1
        return add_incoming_identities(*args, **kwargs)

    def record_embedding_fingerprint(settings: Settings) -> str:
        nonlocal fingerprint_calls
        fingerprint_calls += 1
        return embedding_fingerprint(settings)

    def record_resolution(*args, **kwargs):
        nonlocal resolution_calls
        resolution_calls += 1
        return resolve_links(*args, **kwargs)

    def record_projection_hash(*args, **kwargs):
        nonlocal projection_hash_calls
        projection_hash_calls += 1
        return projection_fingerprint(*args, **kwargs)

    monkeypatch.setattr(
        ExternalSourceSynchronizer,
        "_add_incoming_reference_identities",
        record_catalog_build,
    )
    monkeypatch.setattr(
        sync_module,
        "external_source_embedding_fingerprint",
        record_embedding_fingerprint,
    )
    monkeypatch.setattr(sync_module, "resolve_document_links", record_resolution)
    monkeypatch.setattr(
        sync_module,
        "resolved_projection_fingerprint",
        record_projection_hash,
    )
    synchronizer = ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=runtime,
        progress_reporter=progress.append,
    )

    result = await synchronizer.synchronize(ExternalSource.NLAB)
    current_result = await synchronizer.synchronize(ExternalSource.NLAB)

    unrelated = upstream / "pages" / "3"
    unrelated.mkdir()
    (unrelated / "name").write_text("Unrelated page", encoding="utf-8")
    (unrelated / "content.md").write_text("Unrelated content.\n", encoding="utf-8")
    _git(upstream, "add", "pages/3")
    _git(upstream, "commit", "-m", "Add unrelated page")
    updated_commit = _git(upstream, "rev-parse", "HEAD")
    unrelated_result = await synchronizer.synchronize(ExternalSource.NLAB)
    rebuilt_result = await synchronizer.synchronize(ExternalSource.NLAB, rebuild=True)

    assert result.current_commit == expected_commit
    assert result.changed_documents == 2
    assert current_result.was_current
    assert current_result.changed_documents == 0
    assert unrelated_result.changed_documents == 1
    assert rebuilt_result.rebuilt
    assert rebuilt_result.was_current is False
    assert rebuilt_result.changed_documents == 3
    assert parsed_source_keys.count("pages/1/content.md") == 4
    assert parsed_source_keys.count("pages/2/content.md") == 4
    assert parsed_source_keys.count("pages/3/content.md") == 2
    assert catalog_builds == 4
    assert fingerprint_calls == 4
    assert resolution_calls == 10
    assert projection_hash_calls == 10
    assert runtime.calls == 6
    assert not hasattr(sync_module.ExternalSourceReferenceCatalog, "fingerprint")
    assert any(item.stage == "current" for item in progress)
    async with session_factory() as session:
        documents = list(
            await session.scalars(
                select(ExternalSourceDocument)
                .options(selectinload(ExternalSourceDocument.chunks))
                .order_by(ExternalSourceDocument.title)
            )
        )
        assert [document.title for document in documents] == [
            "First page",
            "Second page",
            "Unrelated page",
        ]
        assert all(
            chunk.embedding is not None
            for document in documents
            for chunk in document.chunks
        )
        assert (
            await ExternalSourceRepository(session).current_commit(ExternalSource.NLAB)
            == updated_commit
        )


@pytest.mark.toolchain
async def test_nlab_sync_resolves_only_admitted_cross_corpus_targets(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    wikipedia = wikipedia_article_to_document(
        "Zeta_widget_(fixture)",
        "Zeta widget (fixture)",
        "<p>A zeta widget is a fixture structure.</p>"
        "<h2>Definition</h2><p>The widget invariants.</p>",
    )
    definition = next(
        section for section in wikipedia.sections if section.title == "Definition"
    )
    stacks = parse_stacks_document(
        "fixture-schemes.tex",
        "\\section{Fixture separation}\\label{lemma-separated}\nTagged text.\n",
        tags={"lemma-separated": "Z1AB"},
    )
    tagged_section = next(
        section for section in stacks.sections if section.tag == "Z1AB"
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            wikipedia,
            build_external_source_chunks(wikipedia),
        )
        await ExternalSourceRepository(session).replace_document(
            stacks,
            build_external_source_chunks(stacks),
        )

    upstream = tmp_path / "upstream-cross-corpus"
    upstream.mkdir()
    _git(upstream, "init", "--initial-branch=main")
    _git(upstream, "config", "user.email", "reference-test@example.invalid")
    _git(upstream, "config", "user.name", "Reference Test")
    page = upstream / "pages" / "1"
    page.mkdir(parents=True)
    (page / "name").write_text("Cross corpus", encoding="utf-8")
    (page / "content.md").write_text(
        "[definition](https://en.wikipedia.org/wiki/Zeta_widget_(fixture)#Definition)\n"
        "[tag](https://stacks.math.columbia.edu/tag/Z1AB)\n"
        "[absent](https://en.wikipedia.org/wiki/Absent_page#Definition)\n",
        encoding="utf-8",
    )
    _git(upstream, "add", "pages")
    _git(upstream, "commit", "-m", "Add cross-corpus links")

    settings = Settings(
        _env_file=None,
        database_url="sqlite+aiosqlite:///unused",
        external_source_corpora_dir=tmp_path / "workspaces-cross-corpus",
        external_source_nlab_repository_url=upstream.as_uri(),
        external_source_nlab_branch="main",
        pgvector_dimensions=3,
    )
    await ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(),
    ).synchronize(ExternalSource.NLAB)

    async with session_factory() as session:
        document = await session.scalar(
            select(ExternalSourceDocument)
            .where(ExternalSourceDocument.source == "nlab")
            .options(selectinload(ExternalSourceDocument.link_occurrences))
        )
        assert document is not None
        occurrences = sorted(document.link_occurrences, key=lambda item: item.ordinal)
        assert occurrences[0].resolution_status == "resolved"
        assert occurrences[0].target_source == "wikipedia"
        assert occurrences[0].target_source_key == "Zeta_widget_(fixture)"
        assert occurrences[0].target_section_key == definition.key
        assert occurrences[1].resolution_status == "resolved"
        assert occurrences[1].target_source == "stacks"
        assert occurrences[1].target_title == "fixture-schemes.tex"
        assert occurrences[1].target_source_key == "fixture-schemes.tex"
        assert occurrences[1].target_section_key == tagged_section.key
        assert occurrences[2].resolution_status == "unresolved"
        assert occurrences[2].target_source_key is None


async def test_stored_catalog_preserves_admitted_nlab_redirect_aliases(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    redirect = parse_nlab_document(
        "pages/1/content.md",
        "!redirect [[Former name]]\n",
        title="Current name",
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            redirect,
            build_external_source_chunks(redirect),
        )

    async with session_factory() as session:
        catalog = await stored_reference_catalog(
            session,
            exclude_source=ExternalSource.WIKIPEDIA,
        )
        assert not session.identity_map
        status, target = catalog.resolve("nlab", "Former name")

    assert status == "resolved"
    assert target is not None
    assert target.article == "pages/1/content.md"
    assert target.title == "Current name"


async def test_stored_and_incoming_catalogs_share_nlab_title_and_label_identities(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source_key = "pages/7/content.md"
    title = "Synthetic target"
    source = """+-- {: .num_remark #DR}
###### Description
Invented body.
=--
See [the reduction](#DR).
"""
    document = parse_nlab_document(source_key, source, title=title)
    section = next(item for item in document.sections if item.label == "DR")
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            document,
            build_external_source_chunks(document),
        )
    async with session_factory() as session:
        stored = await stored_reference_catalog(
            session,
            exclude_source=ExternalSource.WIKIPEDIA,
        )
    resolved_self_link = resolve_document_links(document, stored).link_occurrences[0]
    assert resolved_self_link.resolution_status == "resolved"
    assert resolved_self_link.target is not None
    assert resolved_self_link.target.section_key == section.key

    class _Workspace:
        def read_blob(self, commit: str, path: str) -> str:
            assert commit == "prepared"
            return title if path.endswith("/name") else source

    incoming = ExternalSourceSynchronizer._add_incoming_reference_identities(
        object(),  # type: ignore[arg-type]
        ExternalSourceReferenceCatalog(),
        _Workspace(),  # type: ignore[arg-type]
        sync_module.ExternalSourceUpdatePlan(
            source=ExternalSource.NLAB,
            previous_commit=None,
            current_commit="prepared",
            changed_source_keys=(source_key,),
        ),
        (),
    )

    for identity in ("Description", "DR"):
        stored_status, stored_target = stored.resolve(
            "nlab",
            f"{title}#{identity}",
            source_key=source_key,
        )
        incoming_status, incoming_target = incoming.resolve(
            "nlab",
            f"{title}#{identity}",
            source_key=source_key,
        )
        assert (stored_status, stored_target) == ("resolved", incoming_target)
        assert incoming_status == "resolved"
        assert stored_target is not None
        assert stored_target.section_key == section.key

    status, cross_document = incoming.resolve(
        "nlab",
        f"{title}#DR",
        source_key="pages/other/content.md",
    )
    assert status == "resolved"
    assert cross_document is not None
    assert cross_document.section_key == section.key
