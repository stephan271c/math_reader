from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.references.models import ReferenceDocument, ReferenceSource
from app.references.repository import ReferenceRepository
from app.references.sync import (
    CorpusGitSpec,
    GitCorpusWorkspace,
    ReferenceCorpusSynchronizer,
    _parse_stacks_tags,
    _stacks_tags_for_source,
)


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
    )
    assert plan.deleted_source_keys == ("pages/3/4/5/345/content.md",)
    assert ("git", "fetch", "--prune", "--depth=1", "origin", "main") in calls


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
    workspace = GitCorpusWorkspace(
        root=tmp_path,
        spec=CorpusGitSpec(ReferenceSource.STACKS, "unused", "master"),
        timeout_seconds=1,
        command_runner=run,
    )

    plan = workspace.prepare(previous)

    assert plan.changed_source_keys == ("fixture-schemes.tex",)
    assert plan.stacks_tags == {"fixture-schemes-lemma-separated": "Z1AB"}


async def test_sync_failure_rolls_back_documents_and_commit_state(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, current = "a" * 40, "b" * 40

    async with session_factory() as session, session.begin():
        await ReferenceRepository(session).record_completed_sync(
            ReferenceSource.NLAB, previous
        )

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
                "deleted_source_keys": (),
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
            == 0
        )
