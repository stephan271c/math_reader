from __future__ import annotations

import asyncio
from pathlib import Path
import subprocess

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.models import (
    ExternalSourceDocument,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
    ExternalSource,
)
from app.external_sources.parsing import parse_nlab_document
import app.external_sources.sync as sync_module
from app.external_sources.repository import (
    ExternalSourceRepository,
    ExternalSourceSyncConflictError,
)
from app.external_sources.sync import (
    ExternalSourceGitSpec,
    ExternalSourceSyncResult,
    GitExternalSourceWorkspace,
    ExternalSourceSynchronizer,
    _parse_stacks_tags,
    _stacks_tags_for_source,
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
    )
    synchronizers = (
        ExternalSourceSynchronizer(session_factory, settings=settings),
        ExternalSourceSynchronizer(session_factory, settings=settings),
    )
    active = 0
    maximum_active = 0

    async def fake_locked(
        self: ExternalSourceSynchronizer,
        source: ExternalSource,
        *,
        rebuild: bool = False,
    ) -> ExternalSourceSyncResult:
        nonlocal active, maximum_active
        del self, rebuild
        active += 1
        maximum_active = max(maximum_active, active)
        await asyncio.sleep(0)
        active -= 1
        return ExternalSourceSyncResult(source, None, "a" * 40, 0, 0)

    monkeypatch.setattr(ExternalSourceSynchronizer, "_synchronize_locked", fake_locked)

    await asyncio.gather(
        *(item.synchronize(ExternalSource.NLAB) for item in synchronizers)
    )

    assert maximum_active == 1


def test_git_workspace_classifies_incremental_changes_without_network(
    tmp_path: Path,
) -> None:
    previous, current = "a" * 40, "b" * 40
    calls: list[tuple[str, ...]] = []

    def run(arguments: tuple[str, ...], *, cwd: Path | None, timeout: float) -> str:
        del cwd, timeout
        calls.append(arguments)
        command = arguments[1:]
        if command == ("rev-parse", "FETCH_HEAD"):
            return current + "\n"
        if command == ("cat-file", "-e", f"{previous}^{{commit}}"):
            return ""
        if command[:3] == ("diff", "--name-status", "--no-renames"):
            return (
                "M\tpages/1/2/3/123/name\n"
                "M\tpages/1/2/3/123/content.md\n"
                "A\tpages/2/3/4/234/content.md\n"
                "D\tpages/3/4/5/345/content.md\n"
                "D\tpages/4/5/6/456/content.md\n"
                "A\tpages/5/6/7/567/content.md\n"
                "M\tREADME\n"
            )
        return ""

    workspace_path = tmp_path / "nlab"
    (workspace_path / ".git").mkdir(parents=True)
    workspace = GitExternalSourceWorkspace(
        root=tmp_path,
        spec=ExternalSourceGitSpec(ExternalSource.NLAB, "unused", "main"),
        timeout_seconds=1,
        command_runner=run,
    )

    plan = workspace.prepare(previous)

    assert plan.changed_source_keys == (
        "pages/1/2/3/123/content.md",
        "pages/2/3/4/234/content.md",
        "pages/5/6/7/567/content.md",
    )
    assert plan.deleted_source_keys == (
        "pages/3/4/5/345/content.md",
        "pages/4/5/6/456/content.md",
    )
    assert ("git", "fetch", "--prune", "--depth=1", "origin", "main") in calls
    assert ("git", "checkout", "--detach", "--force", current) in calls


def test_initial_workspace_prepares_one_checkout_and_reads_files_locally(
    tmp_path: Path,
) -> None:
    current = "b" * 40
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

    plan = workspace.prepare(None)

    assert plan.changed_source_keys == (
        "pages/1/content.md",
        "pages/2/content.md",
    )
    assert workspace.read_blob(current, "pages/1/content.md") == "First"
    assert workspace.read_blob(current, "pages/2/name") == "Second page"
    assert not any(call[1:2] == ("show",) for call in calls)


def test_same_commit_workspace_is_current_unless_rebuild_is_explicit(
    tmp_path: Path,
) -> None:
    current = "b" * 40
    calls: list[tuple[str, ...]] = []

    def run(arguments: tuple[str, ...], *, cwd: Path | None, timeout: float) -> str:
        del cwd, timeout
        calls.append(arguments)
        command = arguments[1:]
        if command == ("rev-parse", "FETCH_HEAD"):
            return current
        if command[:3] == ("ls-tree", "-r", "--name-only"):
            return "pages/1/content.md\npages/1/name\n"
        return ""

    workspace_path = tmp_path / "nlab"
    (workspace_path / ".git").mkdir(parents=True)
    (workspace_path / "pages/1").mkdir(parents=True)
    (workspace_path / "pages/1/content.md").write_text("First", encoding="utf-8")
    (workspace_path / "pages/1/name").write_text("First page", encoding="utf-8")
    workspace = GitExternalSourceWorkspace(
        root=tmp_path,
        spec=ExternalSourceGitSpec(ExternalSource.NLAB, "unused", "main"),
        timeout_seconds=1,
        command_runner=run,
    )

    current_plan = workspace.prepare(current)
    rebuilt_plan = workspace.prepare(current, rebuild=True)

    assert current_plan.is_current
    assert current_plan.changed_source_keys == ()
    assert rebuilt_plan.is_current is False
    assert rebuilt_plan.rebuild is True
    assert rebuilt_plan.changed_source_keys == ("pages/1/content.md",)
    assert workspace.read_blob(current, "pages/1/content.md") == "First"
    assert sum(call[1:2] == ("ls-tree",) for call in calls) == 1
    assert not any(call[1:2] == ("show",) for call in calls)


def test_forced_workspace_preparation_does_not_read_the_previous_git_tree(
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
            return "schemes.tex\nREADME\ntags/tags\n"
        if command[:1] in {("cat-file",), ("diff",)}:
            raise AssertionError("a rebuild must not inspect the previous Git tree")
        if command == ("fetch", "--depth=1", "origin", previous):
            raise AssertionError("a rebuild must not fetch the previous Git object")
        return ""

    workspace_path = tmp_path / "stacks"
    (workspace_path / ".git").mkdir(parents=True)
    (workspace_path / "tags").mkdir()
    (workspace_path / "fixture-schemes.tex").write_text("current source", encoding="utf-8")
    (workspace_path / "tags/tags").write_text(
        "Z1AB,schemes-lemma-current\n", encoding="utf-8"
    )
    workspace = GitExternalSourceWorkspace(
        root=tmp_path,
        spec=ExternalSourceGitSpec(ExternalSource.STACKS, "unused", "master"),
        timeout_seconds=1,
        command_runner=run,
    )

    plan = workspace.prepare(previous, rebuild=True)

    assert plan.previous_commit == previous
    assert plan.current_commit == current
    assert plan.changed_source_keys == ("fixture-schemes.tex",)
    assert plan.deleted_source_keys == ()
    assert plan.stacks_tags == {"schemes-lemma-current": "Z1AB"}
    assert ("git", "checkout", "--detach", "--force", current) in calls


def test_stacks_tag_manifest_accepts_both_common_orientations() -> None:
    assert _parse_stacks_tags("Z1AB lemma-map\nlemma-other: Z2CD\n") == {
        "lemma-map": "Z1AB",
        "lemma-other": "Z2CD",
    }
    assert (
        _stacks_tags_for_source({"fixture-schemes-lemma-separated": "Z1AB"}, "fixture-schemes.tex")[
            "lemma-separated"
        ]
        == "Z1AB"
    )


def test_stacks_manifest_change_reindexes_all_tex_sources(tmp_path: Path) -> None:
    previous, current = "a" * 40, "b" * 40

    def run(arguments: tuple[str, ...], *, cwd: Path | None, timeout: float) -> str:
        del cwd, timeout
        command = arguments[1:]
        if command == ("rev-parse", "FETCH_HEAD"):
            return current
        if command == ("cat-file", "-e", f"{previous}^{{commit}}"):
            return ""
        if command[:3] == ("diff", "--name-status", "--no-renames"):
            return "M\ttags/tags\n"
        if command[:3] == ("ls-tree", "-r", "--name-only"):
            return "schemes.tex\nREADME\ntags/tags\n"
        if command == ("show", f"{current}:tags/tags"):
            return "Z1AB,fixture-schemes-lemma-separated\n"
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

    plan = workspace.prepare(previous)

    assert plan.changed_source_keys == ("fixture-schemes.tex",)
    assert plan.stacks_tags == {"fixture-schemes-lemma-separated": "Z1AB"}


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
async def test_initial_sync_smoke_uses_real_local_git_checkout(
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
    )
    parsed_source_keys: list[str] = []
    parse_external_source_file = sync_module.parse_external_source_file

    def record_parse(source: str, source_key: str, raw_source: str, **kwargs):
        parsed_source_keys.append(source_key)
        return parse_external_source_file(source, source_key, raw_source, **kwargs)

    monkeypatch.setattr(sync_module, "parse_external_source_file", record_parse)
    progress = []
    synchronizer = ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        progress_reporter=progress.append,
    )
    result = await synchronizer.synchronize(ExternalSource.NLAB)
    current_result = await synchronizer.synchronize(ExternalSource.NLAB)
    rebuilt_result = await synchronizer.synchronize(ExternalSource.NLAB, rebuild=True)

    assert result.current_commit == expected_commit
    assert result.changed_documents == 2
    assert current_result.was_current
    assert current_result.changed_documents == 0
    assert rebuilt_result.rebuilt
    assert rebuilt_result.was_current is False
    assert rebuilt_result.changed_documents == 2
    assert parsed_source_keys.count("pages/1/content.md") == 2
    assert parsed_source_keys.count("pages/2/content.md") == 2
    assert any(item.stage == "current" for item in progress)
    assert any(item.stage == "rebuilding" for item in progress)
    async with session_factory() as session:
        documents = list(
            await session.scalars(
                select(ExternalSourceDocument).order_by(ExternalSourceDocument.title)
            )
        )
        assert [document.title for document in documents] == [
            "First page",
            "Second page",
        ]
        assert (
            await ExternalSourceRepository(session).current_commit(ExternalSource.NLAB)
            == expected_commit
        )


async def test_same_commit_rebuild_replaces_the_complete_selected_source(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    current = "a" * 40
    workspace_path = tmp_path / "workspaces" / "nlab"
    (workspace_path / ".git").mkdir(parents=True)
    for page_id, title in (("1", "Current one"), ("2", "Current two")):
        page = workspace_path / "pages" / page_id
        page.mkdir(parents=True)
        (page / "name").write_text(title, encoding="utf-8")
        (page / "content.md").write_text(
            f"# {title}\n\nAuthoritative content for {title}.\n", encoding="utf-8"
        )

    def run(arguments: tuple[str, ...], *, cwd: Path | None, timeout: float) -> str:
        del cwd, timeout
        command = arguments[1:]
        if command == ("rev-parse", "FETCH_HEAD"):
            return current
        if command[:3] == ("ls-tree", "-r", "--name-only"):
            return (
                "pages/1/content.md\npages/1/name\n"
                "pages/2/content.md\npages/2/name\nREADME\n"
            )
        return ""

    async with session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        stale_current = parse_nlab_document(
            "pages/1/content.md", "# Stale\n\nStale content.\n", title="Stale"
        )
        obsolete = parse_nlab_document(
            "pages/obsolete/content.md",
            "# Obsolete\n\nObsolete indexed content.\n",
            title="Obsolete",
        )
        await repository.replace_document(
            stale_current, build_external_source_chunks(stale_current)
        )
        obsolete_record = await repository.replace_document(
            obsolete, build_external_source_chunks(obsolete)
        )
        obsolete_document_id = obsolete_record.id
        await repository.record_completed_sync(ExternalSource.NLAB, current)

    settings = Settings(
        _env_file=None,
        database_url="sqlite+aiosqlite:///unused",
        external_source_corpora_dir=tmp_path / "workspaces",
    )
    result = await ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        command_runner=run,
    ).synchronize(ExternalSource.NLAB, rebuild=True)

    assert result.rebuilt
    assert result.current_commit == current
    assert result.changed_documents == 2
    assert result.deleted_documents == 0
    async with session_factory() as session:
        documents = list(
            await session.scalars(
                select(ExternalSourceDocument).order_by(
                    ExternalSourceDocument.source_key
                )
            )
        )
        assert [document.source_key for document in documents] == [
            "pages/1/content.md",
            "pages/2/content.md",
        ]
        assert [document.title for document in documents] == [
            "Current one",
            "Current two",
        ]
        assert (
            await session.scalar(
                select(func.count())
                .select_from(ExternalSourceSection)
                .where(ExternalSourceSection.document_id == obsolete_document_id)
            )
            == 0
        )
        assert (
            await session.scalar(
                select(func.count())
                .select_from(ExternalSourceSearchChunk)
                .where(ExternalSourceSearchChunk.document_id == obsolete_document_id)
            )
            == 0
        )


async def test_sync_failure_rolls_back_documents_and_commit_state(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous = "a" * 40

    async with session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        existing_documents = (
            parse_nlab_document(
                "pages/existing/content.md",
                "# Existing\n\nAuthoritative old content.",
                title="Existing",
            ),
            parse_nlab_document(
                "pages/second/content.md",
                "# Second\n\nSecond authoritative old content.",
                title="Second",
            ),
        )
        for existing in existing_documents:
            await repository.replace_document(
                existing, build_external_source_chunks(existing)
            )
        await repository.record_completed_sync(ExternalSource.NLAB, previous)

    settings = Settings(
        _env_file=None,
        database_url="sqlite+aiosqlite:///unused",
        external_source_corpora_dir=tmp_path,
    )
    synchronizer = ExternalSourceSynchronizer(session_factory, settings=settings)
    workspace = synchronizer._workspace(ExternalSource.NLAB)
    monkeypatch.setattr(synchronizer, "_workspace", lambda source: workspace)
    monkeypatch.setattr(
        workspace,
        "prepare",
        lambda commit, *, rebuild=False: type(
            "Plan",
            (),
            {
                "source": ExternalSource.NLAB,
                "previous_commit": previous,
                "current_commit": previous,
                "changed_source_keys": ("bad.md",),
                "deleted_source_keys": (),
                "stacks_tags": None,
                "is_current": False,
                "rebuild": rebuild,
            },
        )(),
    )
    monkeypatch.setattr(workspace, "read_blob", lambda commit, key: "content")
    monkeypatch.setattr(
        "app.external_sources.sync.parse_external_source_file",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("parse failed")),
    )

    with pytest.raises(ValueError):
        await synchronizer.synchronize(ExternalSource.NLAB, rebuild=True)

    async with session_factory() as session:
        repository = ExternalSourceRepository(session)
        assert await repository.current_commit(ExternalSource.NLAB) == previous
        assert (
            await session.scalar(
                select(func.count()).select_from(ExternalSourceDocument)
            )
            == 2
        )
        documents = list(
            await session.scalars(
                select(ExternalSourceDocument).order_by(
                    ExternalSourceDocument.source_key
                )
            )
        )
        assert [
            (document.source_key, document.raw_source) for document in documents
        ] == [
            (
                "pages/existing/content.md",
                "# Existing\n\nAuthoritative old content.",
            ),
            (
                "pages/second/content.md",
                "# Second\n\nSecond authoritative old content.",
            ),
        ]
        assert await session.scalar(
            select(func.count()).select_from(ExternalSourceSection)
        ) == sum(len(document.sections) for document in existing_documents)
        assert await session.scalar(
            select(func.count()).select_from(ExternalSourceSearchChunk)
        ) == sum(
            len(build_external_source_chunks(document))
            for document in existing_documents
        )


async def test_forced_rebuild_conflict_fails_before_document_reads_or_mutation(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        database_url="sqlite+aiosqlite:///unused",
        external_source_corpora_dir=tmp_path,
    )
    synchronizer = ExternalSourceSynchronizer(session_factory, settings=settings)
    workspace = synchronizer._workspace(ExternalSource.NLAB)
    monkeypatch.setattr(synchronizer, "_workspace", lambda source: workspace)
    monkeypatch.setattr(
        workspace,
        "prepare",
        lambda commit, *, rebuild=False: type(
            "Plan",
            (),
            {
                "source": ExternalSource.NLAB,
                "previous_commit": commit,
                "current_commit": "b" * 40,
                "changed_source_keys": ("pages/new/content.md",),
                "deleted_source_keys": ("pages/old/content.md",),
                "stacks_tags": None,
                "is_current": False,
                "rebuild": rebuild,
            },
        )(),
    )
    read_called = False
    mutation_called = False

    def unexpected_read(*_args):
        nonlocal read_called
        read_called = True
        return "unexpected"

    async def conflict(*_args):
        raise ExternalSourceSyncConflictError("concurrent sync")

    async def unexpected_mutation(*_args):
        nonlocal mutation_called
        mutation_called = True

    monkeypatch.setattr(workspace, "read_blob", unexpected_read)
    monkeypatch.setattr(ExternalSourceRepository, "lock_and_require_commit", conflict)
    monkeypatch.setattr(
        ExternalSourceRepository, "delete_documents_for_source", unexpected_mutation
    )
    monkeypatch.setattr(
        ExternalSourceRepository, "delete_document", unexpected_mutation
    )
    monkeypatch.setattr(
        ExternalSourceRepository, "replace_document", unexpected_mutation
    )

    with pytest.raises(ExternalSourceSyncConflictError, match="concurrent sync"):
        await synchronizer.synchronize(ExternalSource.NLAB, rebuild=True)

    assert read_called is False
    assert mutation_called is False
