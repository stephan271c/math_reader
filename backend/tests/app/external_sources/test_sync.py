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
from app.external_sources.models import ExternalSource, ExternalSourceDocument
from app.external_sources.repository import ExternalSourceRepository
import app.external_sources.sync as sync_module
from app.external_sources.sync import (
    ExternalSourceGitSpec,
    ExternalSourceSynchronizer,
    ExternalSourceSyncResult,
    GitExternalSourceWorkspace,
    _parse_stacks_tags,
    _stacks_tags_for_source,
)


class _EmbeddingRuntime:
    def __init__(self, dimensions: int = 3) -> None:
        self.dimensions = dimensions

    def embed_texts(self, texts: list[str], **_: object) -> list[list[float]]:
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
    assert (
        _stacks_tags_for_source({"fixture-schemes-lemma-separated": "Z1AB"}, "fixture-schemes.tex")[
            "lemma-separated"
        ]
        == "Z1AB"
    )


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
    synchronizer = ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(),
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
        ]
        assert all(
            chunk.embedding is not None
            for document in documents
            for chunk in document.chunks
        )
        assert (
            await ExternalSourceRepository(session).current_commit(ExternalSource.NLAB)
            == expected_commit
        )
