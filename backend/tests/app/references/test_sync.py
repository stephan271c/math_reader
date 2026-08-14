from __future__ import annotations

import asyncio
from pathlib import Path
import subprocess

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.references.chunking import build_reference_chunks
from app.references.models import ReferenceDocument, ReferenceSource
from app.references.parsing import parse_nlab_document
from app.references.repository import ReferenceRepository
from app.references.sync import (
    CorpusGitSpec,
    CorpusSyncResult,
    GitCorpusWorkspace,
    ReferenceCorpusSynchronizer,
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
        reference_corpora_dir=tmp_path,
    )
    synchronizers = (
        ReferenceCorpusSynchronizer(session_factory, settings=settings),
        ReferenceCorpusSynchronizer(session_factory, settings=settings),
    )
    active = 0
    maximum_active = 0

    async def fake_locked(
        self: ReferenceCorpusSynchronizer, source: ReferenceSource
    ) -> CorpusSyncResult:
        nonlocal active, maximum_active
        del self
        active += 1
        maximum_active = max(maximum_active, active)
        await asyncio.sleep(0)
        active -= 1
        return CorpusSyncResult(source, None, "a" * 40, 0, 0)

    monkeypatch.setattr(ReferenceCorpusSynchronizer, "_synchronize_locked", fake_locked)

    await asyncio.gather(
        *(item.synchronize(ReferenceSource.NLAB) for item in synchronizers)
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
    workspace = GitCorpusWorkspace(
        root=tmp_path,
        spec=CorpusGitSpec(ReferenceSource.NLAB, "unused", "main"),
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
    workspace = GitCorpusWorkspace(
        root=tmp_path,
        spec=CorpusGitSpec(ReferenceSource.NLAB, "unused", "main"),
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
    workspace = GitCorpusWorkspace(
        root=tmp_path,
        spec=CorpusGitSpec(ReferenceSource.STACKS, "unused", "master"),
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
        reference_corpora_dir=tmp_path / "workspaces",
        reference_nlab_repository_url=upstream.as_uri(),
        reference_nlab_branch="main",
    )
    result = await ReferenceCorpusSynchronizer(
        session_factory, settings=settings
    ).synchronize(ReferenceSource.NLAB)

    assert result.current_commit == expected_commit
    assert result.changed_documents == 2
    async with session_factory() as session:
        documents = list(
            await session.scalars(
                select(ReferenceDocument).order_by(ReferenceDocument.title)
            )
        )
        assert [document.title for document in documents] == [
            "First page",
            "Second page",
        ]
        assert (
            await ReferenceRepository(session).current_commit(ReferenceSource.NLAB)
            == expected_commit
        )


async def test_sync_failure_rolls_back_documents_and_commit_state(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, current = "a" * 40, "b" * 40

    async with session_factory() as session, session.begin():
        repository = ReferenceRepository(session)
        existing = parse_nlab_document(
            "pages/existing/content.md", "Authoritative old content", title="Existing"
        )
        await repository.replace_document(existing, build_reference_chunks(existing))
        await repository.record_completed_sync(ReferenceSource.NLAB, previous)

    settings = Settings(
        _env_file=None,
        database_url="sqlite+aiosqlite:///unused",
        reference_corpora_dir=tmp_path,
    )
    synchronizer = ReferenceCorpusSynchronizer(session_factory, settings=settings)
    workspace = synchronizer._workspace(ReferenceSource.NLAB)
    monkeypatch.setattr(synchronizer, "_workspace", lambda source: workspace)
    monkeypatch.setattr(
        workspace,
        "prepare",
        lambda commit: type(
            "Plan",
            (),
            {
                "source": ReferenceSource.NLAB,
                "previous_commit": previous,
                "current_commit": current,
                "changed_source_keys": ("bad.md",),
                "deleted_source_keys": ("pages/existing/content.md",),
                "stacks_tags": None,
                "is_current": False,
            },
        )(),
    )
    monkeypatch.setattr(workspace, "read_blob", lambda commit, key: "content")
    monkeypatch.setattr(
        "app.references.sync.parse_reference_file",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("parse failed")),
    )

    with pytest.raises(ValueError):
        await synchronizer.synchronize(ReferenceSource.NLAB)

    async with session_factory() as session:
        repository = ReferenceRepository(session)
        assert await repository.current_commit(ReferenceSource.NLAB) == previous
        assert (
            await session.scalar(select(func.count()).select_from(ReferenceDocument))
            == 1
        )
        existing = await repository.get_document(
            ReferenceSource.NLAB, "pages/existing/content.md"
        )
        assert existing is not None
        assert existing.raw_source == "Authoritative old content"
