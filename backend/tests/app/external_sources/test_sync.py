from __future__ import annotations

import asyncio
from pathlib import Path
import subprocess
from uuid import uuid4

import pytest
from billiard.exceptions import SoftTimeLimitExceeded
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.external_sources.catalog import stored_reference_catalog
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.models import (
    ExternalSource,
    ExternalSourceDocument,
    ExternalSourceSyncState,
)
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
    def __init__(self, dimensions: int = 1024) -> None:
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


class _IdentityWorkspace:
    def __init__(self, documents: dict[str, str], titles: dict[str, str]) -> None:
        self.documents = documents
        self.titles = titles
        self.reads: list[str] = []

    def read_blob(self, _commit: str, source_key: str) -> str:
        self.reads.append(source_key)
        if source_key.endswith("/name"):
            return self.titles[str(Path(source_key).parent / "content.md")]
        return self.documents[source_key]


@pytest.mark.parametrize("candidate_count", [1, 9])
async def test_nlab_candidates_are_scanned_then_fully_parsed_for_small_and_large_sets(
    monkeypatch: pytest.MonkeyPatch,
    candidate_count: int,
) -> None:
    source_keys = tuple(
        f"pages/{index}/content.md" for index in range(1, candidate_count + 1)
    )
    target_title = f"Page {candidate_count}"
    workspace = _IdentityWorkspace(
        {
            source_key: (
                f"# Page {index}\n"
                + (
                    f"See [[{target_title}]].\n"
                    if index == 1 and candidate_count > 1
                    else "Body.\n"
                )
            )
            for index, source_key in enumerate(source_keys, start=1)
        },
        {
            source_key: f"Page {index}"
            for index, source_key in enumerate(source_keys, start=1)
        },
    )
    synchronizer = ExternalSourceSynchronizer(
        None,  # type: ignore[arg-type]
        settings=Settings(_env_file=None),
        embedding_runtime=_EmbeddingRuntime(),
    )
    events: list[tuple[str, str]] = []
    discover = sync_module.discover_external_source_identities
    parse_document = sync_module.parse_external_source_file

    def record_scan(source: str, source_key: str, *args, **kwargs):
        events.append(("scan", source_key))
        return discover(source, source_key, *args, **kwargs)

    def record_parse(source: str, source_key: str, raw_source: str, **kwargs):
        events.append(("parse", source_key))
        return parse_document(source, source_key, raw_source, **kwargs)

    monkeypatch.setattr(sync_module, "discover_external_source_identities", record_scan)
    monkeypatch.setattr(sync_module, "parse_external_source_file", record_parse)
    metrics = sync_module._SyncMetrics()
    plan = sync_module.ExternalSourceUpdatePlan(
        source=ExternalSource.NLAB,
        previous_commit=None,
        current_commit="prepared",
        changed_source_keys=source_keys,
    )
    catalog = await synchronizer._discover_incoming_reference_catalog(
        ExternalSourceReferenceCatalog(),
        workspace,  # type: ignore[arg-type]
        plan,
        source_keys,
        (),
        metrics=metrics,
    )

    assert metrics.parsed_documents == 0
    assert events == [("scan", source_key) for source_key in source_keys]
    discovery_reads = [
        path
        for source_key in source_keys
        for path in (source_key, str(Path(source_key).parent / "name"))
    ]
    assert workspace.reads == discovery_reads
    assert metrics.identity_discovery == []
    status, target = catalog.resolve("nlab", target_title)
    assert status == "resolved"
    assert target is not None and target.article == source_keys[-1]

    for source_key in source_keys:
        parsed_input = await synchronizer._read_unresolved_document_input(
            workspace,  # type: ignore[arg-type]
            plan,
            source_key,
            owned_stacks_tags=(),
            metrics=metrics,
        )
        del parsed_input

    assert events == [
        *(("scan", source_key) for source_key in source_keys),
        *(("parse", source_key) for source_key in source_keys),
    ]
    assert workspace.reads == [*discovery_reads, *discovery_reads]
    assert metrics.parsed_documents == candidate_count
    assert metrics.full_parser_invocation_count == candidate_count


async def test_large_stacks_identity_discovery_uses_manifest_without_tex_reads() -> (
    None
):
    source_keys = ("fixture-algebra.tex", "fixture-schemes.tex")

    class NoReadWorkspace:
        def read_blob(self, _commit: str, _source_key: str) -> str:
            raise AssertionError("Stacks identity discovery must not read chapter TeX")

    synchronizer = ExternalSourceSynchronizer(
        None,  # type: ignore[arg-type]
        settings=Settings(_env_file=None),
        embedding_runtime=_EmbeddingRuntime(),
    )
    metrics = sync_module._SyncMetrics()
    await synchronizer._discover_incoming_reference_catalog(
        ExternalSourceReferenceCatalog(),
        NoReadWorkspace(),  # type: ignore[arg-type]
        sync_module.ExternalSourceUpdatePlan(
            source=ExternalSource.STACKS,
            previous_commit=None,
            current_commit="prepared",
            changed_source_keys=source_keys,
            stacks_tags={
                "fixture-algebra-lemma-widget": "Z1AB",
                "fixture-schemes-lemma-separated": "Z2CD",
            },
        ),
        source_keys,
        (
            ("fixture-algebra.tex", "fixture-algebra-lemma-widget", "Z1AB"),
            ("fixture-schemes.tex", "fixture-schemes-lemma-separated", "Z2CD"),
        ),
        metrics=metrics,
    )

    assert metrics.parsed_documents == 0
    assert metrics.identity_discovery == []


async def test_same_source_syncs_serialize_the_mutable_checkout(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://test:test@127.0.0.1:1/unused_test",
        external_source_corpora_dir=tmp_path,
        pgvector_dimensions=1024,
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


def test_workspace_enumerates_checkout_and_reads_pinned_git_blobs(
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
        if command[:3] == ("ls-tree", "-rz", "--name-only"):
            return (
                "pages/1/content.md\0pages/1/name\0"
                "pages/2/content.md\0pages/2/name\0README\0"
            )
        if command[:1] == ("show",):
            return {
                f"{current}:pages/1/content.md": "First",
                f"{current}:pages/2/name": "Second page",
            }[command[1]]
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
    assert ("git", "show", f"{current}:pages/1/content.md") in calls
    assert ("git", "show", f"{current}:pages/2/name") in calls


@pytest.mark.parametrize("legacy_git_directory", [False, True])
def test_workspace_recovers_abandoned_clone_and_git_transaction_locks(
    tmp_path: Path,
    legacy_git_directory: bool,
) -> None:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "--initial-branch=main")
    _git(upstream, "config", "user.email", "sync-test@example.invalid")
    _git(upstream, "config", "user.name", "Sync Test")
    page = upstream / "pages" / "1"
    page.mkdir(parents=True)
    (page / "name").write_text("Page", encoding="utf-8")
    (page / "content.md").write_text("Verified contents.", encoding="utf-8")
    _git(upstream, "add", "pages")
    _git(upstream, "commit", "-m", "Initial snapshot")
    parent_repository = tmp_path / "project"
    parent_repository.mkdir()
    _git(parent_repository, "init", "--initial-branch=main")
    _git(parent_repository, "config", "user.email", "owner@example.invalid")
    _git(parent_repository, "config", "user.name", "Project Owner")
    _git(parent_repository, "remote", "add", "origin", upstream.as_uri())
    owner_file = parent_repository / "user-work.txt"
    owner_file.write_text("Committed user work", encoding="utf-8")
    _git(parent_repository, "add", "user-work.txt")
    _git(parent_repository, "commit", "-m", "User project")
    parent_commit = _git(parent_repository, "rev-parse", "HEAD")
    owner_file.write_text("Uncommitted user work", encoding="utf-8")
    root = parent_repository / ".runtime" / "workspaces"
    workspace = GitExternalSourceWorkspace(
        root=root,
        spec=ExternalSourceGitSpec(ExternalSource.NLAB, upstream.as_uri(), "main"),
        timeout_seconds=5,
    )
    workspace.path.mkdir(parents=True)
    (workspace.path / "unverified").write_text("Partial clone", encoding="utf-8")
    if legacy_git_directory:
        (workspace.path / ".git").mkdir()
    staging = root / ".nlab.clone"
    staging.mkdir()
    (staging / "abandoned").write_text("Partial staging", encoding="utf-8")

    plan = workspace.prepare(None)
    assert (
        workspace.read_blob(plan.current_commit, "pages/1/content.md")
        == "Verified contents."
    )
    assert not staging.exists()
    [quarantined] = root.glob(".nlab.unverified.*")
    assert (quarantined / "unverified").read_text(encoding="utf-8") == "Partial clone"

    for name in ("index.lock", "shallow.lock", "refs/remotes/origin/main.lock"):
        lock = workspace.path / ".git" / name
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text("Abandoned git lock", encoding="utf-8")
    recovered = workspace.prepare(plan.current_commit)
    assert recovered.current_commit == plan.current_commit
    assert not list((workspace.path / ".git").rglob("*.lock"))
    assert _git(parent_repository, "rev-parse", "HEAD") == parent_commit
    assert owner_file.read_text(encoding="utf-8") == "Uncommitted user work"


def test_workspace_remote_head_does_not_hydrate_checkout(tmp_path: Path) -> None:
    upstream = tmp_path / "remote-head-upstream"
    upstream.mkdir()
    _git(upstream, "init", "--initial-branch=main")
    _git(upstream, "config", "user.email", "sync-test@example.invalid")
    _git(upstream, "config", "user.name", "Sync Test")
    (upstream / "README").write_text("head only\n", encoding="utf-8")
    _git(upstream, "add", "README")
    _git(upstream, "commit", "-m", "Initial")

    root = tmp_path / "remote-head-workspaces"
    workspace = GitExternalSourceWorkspace(
        root=root,
        spec=ExternalSourceGitSpec(ExternalSource.NLAB, upstream.as_uri(), "main"),
        timeout_seconds=5,
    )

    assert workspace.remote_head() == _git(upstream, "rev-parse", "HEAD")
    assert not workspace.path.exists()


def test_workspace_reads_symlink_blob_without_following_checkout_target(
    tmp_path: Path,
) -> None:
    upstream = tmp_path / "symlink-upstream"
    upstream.mkdir()
    _git(upstream, "init", "--initial-branch=main")
    _git(upstream, "config", "user.email", "sync-test@example.invalid")
    _git(upstream, "config", "user.name", "Sync Test")
    (upstream / "tags").mkdir()
    (upstream / "tags" / "tags").write_text("", encoding="utf-8")
    (upstream / "data").mkdir()
    target = upstream / "data" / "source.txt"
    target.write_text("first target bytes\n", encoding="utf-8")
    (upstream / "fixture-schemes.tex").symlink_to("data/source.txt")
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-m", "Add admitted symlink")
    previous = _git(upstream, "rev-parse", "HEAD")

    workspace = GitExternalSourceWorkspace(
        root=tmp_path / "symlink-workspaces",
        spec=ExternalSourceGitSpec(ExternalSource.STACKS, upstream.as_uri(), "main"),
        timeout_seconds=5,
    )
    initial = workspace.prepare(None)

    assert initial.changed_source_keys == ("fixture-schemes.tex",)
    assert workspace.read_blob(previous, "fixture-schemes.tex") == "data/source.txt"
    assert workspace.blob_id(previous, "fixture-schemes.tex") == _git(
        upstream, "rev-parse", f"{previous}:fixture-schemes.tex"
    )

    target.write_text("different target bytes\n", encoding="utf-8")
    _git(upstream, "add", "data/source.txt")
    _git(upstream, "commit", "-m", "Change only unadmitted target")
    plan = workspace.incremental(workspace.prepare_checkpoint(previous))

    assert plan.changed_source_keys == ()
    assert plan.deleted_source_keys == ()
    assert (
        workspace.read_blob(plan.current_commit, "fixture-schemes.tex")
        == "data/source.txt"
    )


def test_full_enumeration_is_nul_safe_for_unusual_eligible_path(
    tmp_path: Path,
) -> None:
    upstream = tmp_path / "unusual-path-upstream"
    upstream.mkdir()
    _git(upstream, "init", "--initial-branch=main")
    _git(upstream, "config", "user.email", "sync-test@example.invalid")
    _git(upstream, "config", "user.name", "Sync Test")
    unusual_page = upstream / "pages" / "tab\tpage"
    unusual_page.mkdir(parents=True)
    (unusual_page / "name").write_text("Unusual\n", encoding="utf-8")
    (unusual_page / "content.md").write_text("Pinned content.\n", encoding="utf-8")
    _git(upstream, "add", "pages")
    _git(upstream, "commit", "-m", "Add unusual eligible path")

    workspace = GitExternalSourceWorkspace(
        root=tmp_path / "unusual-path-workspaces",
        spec=ExternalSourceGitSpec(ExternalSource.NLAB, upstream.as_uri(), "main"),
        timeout_seconds=5,
    )
    plan = workspace.prepare(None)
    source_key = "pages/tab\tpage/content.md"

    assert plan.changed_source_keys == (source_key,)
    assert workspace.read_blob(plan.current_commit, source_key) == "Pinned content.\n"


def test_workspace_plans_rename_aware_incremental_diff_from_retained_commits(
    tmp_path: Path,
) -> None:
    upstream = tmp_path / "incremental-upstream"
    upstream.mkdir()
    _git(upstream, "init", "--initial-branch=main")
    _git(upstream, "config", "user.email", "sync-test@example.invalid")
    _git(upstream, "config", "user.name", "Sync Test")
    for page_id in ("1", "2"):
        page = upstream / "pages" / page_id
        page.mkdir(parents=True)
        (page / "name").write_text(f"Page {page_id}\n", encoding="utf-8")
        (page / "content.md").write_text(f"Original {page_id}.\n", encoding="utf-8")
    _git(upstream, "add", "pages")
    _git(upstream, "commit", "-m", "Initial pages")
    previous = _git(upstream, "rev-parse", "HEAD")

    workspace = GitExternalSourceWorkspace(
        root=tmp_path / "incremental-workspaces",
        spec=ExternalSourceGitSpec(ExternalSource.NLAB, upstream.as_uri(), "main"),
        timeout_seconds=5,
    )
    workspace.prepare(None)

    (upstream / "pages" / "1" / "content.md").write_text(
        "Changed one.\n", encoding="utf-8"
    )
    _git(upstream, "mv", "pages/2", "pages/3")
    (upstream / "README").write_text("not admitted\n", encoding="utf-8")
    _git(upstream, "add", "pages", "README")
    _git(upstream, "commit", "-m", "Change and rename")
    current = _git(upstream, "rev-parse", "HEAD")

    checkpoint = workspace.prepare_checkpoint(previous)
    plan = workspace.incremental(checkpoint)

    assert checkpoint.diff_base_available
    assert plan.previous_commit == previous
    assert plan.current_commit == current
    assert plan.changed_source_keys == (
        "pages/1/content.md",
        "pages/3/content.md",
    )
    assert plan.deleted_source_keys == ("pages/2/content.md",)
    assert workspace.read_blob(current, "pages/1/content.md") == "Changed one.\n"
    assert workspace.blob_id(current, "pages/1/content.md") == _git(
        upstream, "rev-parse", f"{current}:pages/1/content.md"
    )


def test_stacks_workspace_enumerates_all_tex_sources_and_loads_tags(
    tmp_path: Path,
) -> None:
    current = "b" * 40

    def run(arguments: tuple[str, ...], *, cwd: Path | None, timeout: float) -> str:
        del cwd, timeout
        command = arguments[1:]
        if command == ("rev-parse", "FETCH_HEAD"):
            return current
        if command[:3] == ("ls-tree", "-rz", "--name-only"):
            return "fixture-schemes.tex\0more.tex\0README\0tags/tags\0"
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

    plan = workspace.prepare("a" * 40, rebuild=True)

    assert plan.changed_source_keys == ("fixture-schemes.tex", "more.tex")
    assert plan.stacks_tags == {"fixture-schemes-lemma-separated": "Z1AB"}
    assert plan.rebuild is True


def test_stacks_manifest_diff_plans_no_unrelated_chapter_blobs(tmp_path: Path) -> None:
    upstream = tmp_path / "stacks-manifest-upstream"
    upstream.mkdir()
    _git(upstream, "init", "--initial-branch=main")
    _git(upstream, "config", "user.email", "sync-test@example.invalid")
    _git(upstream, "config", "user.name", "Sync Test")
    (upstream / "tags").mkdir()
    (upstream / "tags" / "tags").write_text(
        "Z1AB fixture-schemes-lemma-one\nZ2CD fixture-algebra-lemma-two\n",
        encoding="utf-8",
    )
    (upstream / "fixture-schemes.tex").write_text("schemes\n", encoding="utf-8")
    (upstream / "fixture-algebra.tex").write_text("algebra\n", encoding="utf-8")
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-m", "Initial manifest")
    previous = _git(upstream, "rev-parse", "HEAD")

    workspace = GitExternalSourceWorkspace(
        root=tmp_path / "stacks-manifest-workspaces",
        spec=ExternalSourceGitSpec(ExternalSource.STACKS, upstream.as_uri(), "main"),
        timeout_seconds=5,
    )
    workspace.prepare(None)
    (upstream / "tags" / "tags").write_text(
        "Z3EF fixture-schemes-lemma-one\nZ2CD fixture-algebra-lemma-two\n",
        encoding="utf-8",
    )
    _git(upstream, "add", "tags/tags")
    _git(upstream, "commit", "-m", "Move one public tag")

    plan = workspace.incremental(workspace.prepare_checkpoint(previous))

    assert plan.changed_source_keys == ()
    assert plan.deleted_source_keys == ()
    assert plan.previous_stacks_tags == {
        "fixture-schemes-lemma-one": "Z1AB",
        "fixture-algebra-lemma-two": "Z2CD",
    }
    assert plan.stacks_tags == {
        "fixture-schemes-lemma-one": "Z3EF",
        "fixture-algebra-lemma-two": "Z2CD",
    }


def test_missing_diff_base_falls_back_to_explicit_enumeration(tmp_path: Path) -> None:
    previous, current = "a" * 40, "b" * 40
    calls: list[tuple[str, ...]] = []

    def run(arguments: tuple[str, ...], *, cwd: Path | None, timeout: float) -> str:
        del cwd, timeout
        calls.append(arguments)
        command = arguments[1:]
        if command == ("rev-parse", "FETCH_HEAD"):
            return current
        if command[:1] == ("cat-file",) or command == (
            "fetch",
            "--depth=1",
            "origin",
            previous,
        ):
            raise RuntimeError("old object unavailable")
        if command[:3] == ("ls-tree", "-rz", "--name-only"):
            return "pages/1/content.md\0pages/1/name\0"
        if command[:1] == ("diff",):
            raise AssertionError("untrusted base must not be diffed")
        return ""

    workspace_path = tmp_path / "nlab"
    (workspace_path / ".git").mkdir(parents=True)
    (workspace_path / "pages" / "1").mkdir(parents=True)
    (workspace_path / "pages" / "1" / "content.md").write_text(
        "Current\n", encoding="utf-8"
    )
    (workspace_path / "pages" / "1" / "name").write_text("Current\n", encoding="utf-8")
    workspace = GitExternalSourceWorkspace(
        root=tmp_path,
        spec=ExternalSourceGitSpec(ExternalSource.NLAB, "unused", "main"),
        timeout_seconds=1,
        command_runner=run,
    )

    plan = workspace.prepare(previous)

    assert plan.changed_source_keys == ("pages/1/content.md",)
    assert not any(call[1:2] == ("diff",) for call in calls)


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


@pytest.mark.parametrize("source", (ExternalSource.NLAB, ExternalSource.STACKS))
def test_git_input_revision_preserves_content_and_non_content_dependencies(
    tmp_path: Path, source: ExternalSource
) -> None:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "--initial-branch=main")
    _git(upstream, "config", "user.email", "reference-test@example.invalid")
    _git(upstream, "config", "user.name", "Reference Test")
    source_key = (
        "pages/1/content.md" if source is ExternalSource.NLAB else "fixture-groups.tex"
    )
    content = upstream / source_key
    content.parent.mkdir(parents=True, exist_ok=True)
    content.write_text("Original content.\n", encoding="utf-8")
    metadata = (
        content.parent / "name"
        if source is ExternalSource.NLAB
        else upstream / "tags" / "tags"
    )
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(
        "Original title"
        if source is ExternalSource.NLAB
        else "Z1AB fixture-groups-lemma-one\n",
        encoding="utf-8",
    )
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-m", "Add source inputs")
    workspace = GitExternalSourceWorkspace(
        root=tmp_path / "workspaces",
        spec=ExternalSourceGitSpec(source, upstream.as_uri(), "main"),
        timeout_seconds=5,
    )
    plan = workspace.prepare(None)
    baseline = sync_module._effective_git_input_revision(
        workspace, plan, source_key, plan.stacks_tags, "projection", None
    )
    assert (
        sync_module._effective_git_input_revision(
            workspace, plan, source_key, plan.stacks_tags, "changed projection", None
        )
        != baseline
    )
    assert (
        sync_module._effective_git_input_revision(
            workspace, plan, source_key, plan.stacks_tags, "projection", "omit-search"
        )
        != baseline
    )

    (upstream / "README").write_text("Unrelated input", encoding="utf-8")
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-m", "Change unrelated input")
    plan = workspace.prepare(None)
    assert (
        sync_module._effective_git_input_revision(
            workspace, plan, source_key, plan.stacks_tags, "projection", None
        )
        == baseline
    )

    metadata.write_text(
        "Changed title"
        if source is ExternalSource.NLAB
        else "Z2CD fixture-groups-lemma-one\n",
        encoding="utf-8",
    )
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-m", "Change source metadata")
    plan = workspace.prepare(None)
    metadata_revision = sync_module._effective_git_input_revision(
        workspace, plan, source_key, plan.stacks_tags, "projection", None
    )
    assert metadata_revision != baseline

    content.write_text("Changed content.\n", encoding="utf-8")
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-m", "Change source content")
    plan = workspace.prepare(None)
    assert (
        sync_module._effective_git_input_revision(
            workspace, plan, source_key, plan.stacks_tags, "projection", None
        )
        != metadata_revision
    )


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
        database_url="postgresql+asyncpg://test:test@127.0.0.1:1/unused_test",
        external_source_corpora_dir=tmp_path / "workspaces",
        external_source_nlab_repository_url=upstream.as_uri(),
        external_source_nlab_branch="main",
        pgvector_dimensions=1024,
    )
    parsed_source_keys: list[str] = []
    parse_external_source_file = sync_module.parse_external_source_file

    def record_parse(source: str, source_key: str, raw_source: str, **kwargs):
        parsed_source_keys.append(source_key)
        return parse_external_source_file(source, source_key, raw_source, **kwargs)

    monkeypatch.setattr(sync_module, "parse_external_source_file", record_parse)
    progress = []
    runtime = _EmbeddingRuntime()
    fingerprint_calls = 0
    resolution_calls = 0
    projection_hash_calls = 0
    index_fingerprint = sync_module.external_source_index_fingerprint
    resolve_links = sync_module.resolve_document_links
    projection_fingerprint = sync_module.resolved_projection_fingerprint

    def record_index_fingerprint(settings: Settings) -> str:
        nonlocal fingerprint_calls
        fingerprint_calls += 1
        return index_fingerprint(settings)

    def record_resolution(*args, **kwargs):
        nonlocal resolution_calls
        resolution_calls += 1
        return resolve_links(*args, **kwargs)

    def record_projection_hash(*args, **kwargs):
        nonlocal projection_hash_calls
        projection_hash_calls += 1
        return projection_fingerprint(*args, **kwargs)

    monkeypatch.setattr(
        sync_module,
        "external_source_index_fingerprint",
        record_index_fingerprint,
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
    with monkeypatch.context() as current_patch:

        def unexpected_preparation(*_args, **_kwargs):
            raise AssertionError("unchanged remote HEAD must avoid fetch/enumeration")

        current_patch.setattr(
            GitExternalSourceWorkspace, "prepare_checkpoint", unexpected_preparation
        )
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
    assert parsed_source_keys.count("pages/1/content.md") == 2
    assert parsed_source_keys.count("pages/2/content.md") == 2
    assert parsed_source_keys.count("pages/3/content.md") == 2
    # The no-op reads no blobs; the one-page Git diff parses only the addition.
    assert fingerprint_calls == 4
    assert resolution_calls == 6
    assert projection_hash_calls == 6
    assert (result.vectors_computed, unrelated_result.vectors_computed) == (2, 1)
    assert rebuilt_result.vectors_computed == 3
    assert runtime.calls == 3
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
        assert all(
            chunk.display_markdown.strip()
            for document in documents
            for chunk in document.chunks
        )
        assert (
            await ExternalSourceRepository(session).current_commit(ExternalSource.NLAB)
            == updated_commit
        )


async def test_force_rebuild_with_embedding_revision_change_infers_once(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    upstream = tmp_path / "force-rebuild-upstream"
    upstream.mkdir()
    _git(upstream, "init", "--initial-branch=main")
    _git(upstream, "config", "user.email", "sync-test@example.invalid")
    _git(upstream, "config", "user.name", "Sync Test")
    page = upstream / "pages" / "1"
    page.mkdir(parents=True)
    (page / "name").write_text("Rebuild once\n", encoding="utf-8")
    (page / "content.md").write_text("# Rebuild once\n\nBody.\n", encoding="utf-8")
    _git(upstream, "add", "pages")
    _git(upstream, "commit", "-m", "Initial page")

    settings = Settings(
        _env_file=None,
        external_source_corpora_dir=tmp_path / "force-rebuild-workspaces",
        external_source_nlab_repository_url=upstream.as_uri(),
        external_source_nlab_branch="main",
        pgvector_dimensions=1024,
    )
    await ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(),
    ).synchronize("nlab")

    runtime = _EmbeddingRuntime()
    result = await ExternalSourceSynchronizer(
        session_factory,
        settings=settings.model_copy(
            update={"embedding_model_name": "replacement-embedding-model"}
        ),
        embedding_runtime=runtime,
    ).synchronize("nlab", rebuild=True)

    assert result.rebuilt
    assert result.changed_documents == 1
    assert runtime.calls == 1


async def test_interrupted_incremental_retry_keeps_checkpoint_and_skips_fresh_work(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    upstream = tmp_path / "interrupted-incremental-upstream"
    upstream.mkdir()
    _git(upstream, "init", "--initial-branch=main")
    _git(upstream, "config", "user.email", "sync-test@example.invalid")
    _git(upstream, "config", "user.name", "Sync Test")
    for page_id in ("1", "2"):
        page = upstream / "pages" / page_id
        page.mkdir(parents=True)
        (page / "name").write_text(f"Page {page_id}\n", encoding="utf-8")
        (page / "content.md").write_text(
            f"# Page {page_id}\n\nInitial.\n", encoding="utf-8"
        )
    _git(upstream, "add", "pages")
    _git(upstream, "commit", "-m", "Initial")
    completed_commit = _git(upstream, "rev-parse", "HEAD")

    settings = Settings(
        _env_file=None,
        external_source_corpora_dir=tmp_path / "interrupted-workspaces",
        external_source_nlab_repository_url=upstream.as_uri(),
        external_source_nlab_branch="main",
        external_source_embedding_group_max_documents=1,
        pgvector_dimensions=1024,
    )
    await ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(),
    ).synchronize("nlab")

    for page_id in ("1", "2"):
        (upstream / "pages" / page_id / "content.md").write_text(
            f"# Page {page_id}\n\nChanged.\n", encoding="utf-8"
        )
    _git(upstream, "add", "pages")
    _git(upstream, "commit", "-m", "Change two pages")
    candidate_commit = _git(upstream, "rev-parse", "HEAD")

    class FailingRuntime(_EmbeddingRuntime):
        def embed_texts(self, texts: list[str], **kwargs: object) -> list[list[float]]:
            if self.calls == 1:
                raise RuntimeError("injected incremental failure")
            return super().embed_texts(texts, **kwargs)

    with pytest.raises(RuntimeError, match="injected incremental failure"):
        await ExternalSourceSynchronizer(
            session_factory,
            settings=settings,
            embedding_runtime=FailingRuntime(),
        ).synchronize("nlab")

    async with session_factory() as session:
        assert await ExternalSourceRepository(session).current_commit("nlab") == (
            completed_commit
        )

    retry_runtime = _EmbeddingRuntime()
    result = await ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=retry_runtime,
    ).synchronize("nlab")

    assert result.current_commit == candidate_commit
    assert result.changed_documents == 1
    assert retry_runtime.calls == 1


@pytest.mark.parametrize(
    "interruption", [asyncio.CancelledError, SoftTimeLimitExceeded]
)
async def test_interrupted_incremental_reconciles_newer_snapshot_and_reverted_inputs(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    interruption: type[BaseException],
) -> None:
    upstream = tmp_path / "three-snapshots"
    upstream.mkdir()
    _git(upstream, "init", "--initial-branch=main")
    _git(upstream, "config", "user.email", "sync-test@example.invalid")
    _git(upstream, "config", "user.name", "Sync Test")

    def write_page(page_id: str, title: str, content: str) -> None:
        page = upstream / "pages" / page_id
        page.mkdir(parents=True, exist_ok=True)
        (page / "name").write_text(title, encoding="utf-8")
        (page / "content.md").write_text(content, encoding="utf-8")

    for key in ("1", "4", "5", "7", "8", "99"):
        write_page(key, f"Page {key}", f"Initial page {key}.\n")
    write_page("3", "Dependent", "See [[Page 1|the target]].\n")
    _git(upstream, "add", "pages")
    _git(upstream, "commit", "-m", "Snapshot A")
    completed_commit = _git(upstream, "rev-parse", "HEAD")
    settings = Settings(
        _env_file=None,
        external_source_corpora_dir=tmp_path / "three-snapshot-workspaces",
        external_source_nlab_repository_url=upstream.as_uri(),
        external_source_nlab_branch="main",
        external_source_embedding_group_max_documents=1,
        pgvector_dimensions=1024,
    )

    async def documents():
        async with session_factory() as session:
            rows = await session.scalars(
                select(ExternalSourceDocument)
                .where(ExternalSourceDocument.source == "nlab")
                .options(selectinload(ExternalSourceDocument.chunks))
            )
            return {row.source_key: row for row in rows}

    await ExternalSourceSynchronizer(
        session_factory, settings=settings, embedding_runtime=_EmbeddingRuntime()
    ).synchronize("nlab")
    original = await documents()
    write_page("1", "Intermediate title", "Intermediate edit.\n")
    write_page("2", "Temporary addition", "Only exists in B.\n")
    write_page("3", "Dependent", "See [[Intermediate title|the target]].\n")
    write_page("7", "Page 7", "Retain this completed change.\n")
    write_page("99", "Page 99", "Incomplete B edit.\n")
    _git(upstream, "rm", "-r", "pages/4")
    _git(upstream, "mv", "pages/5", "pages/6")
    _git(upstream, "add", "pages")
    _git(upstream, "commit", "-m", "Snapshot B")

    class InterruptedRuntime(_EmbeddingRuntime):
        def embed_texts(self, texts: list[str], **kwargs: object) -> list[list[float]]:
            if any("Incomplete B edit" in text for text in texts):
                raise interruption
            return super().embed_texts(texts, **kwargs)

    with pytest.raises(interruption):
        await ExternalSourceSynchronizer(
            session_factory, settings=settings, embedding_runtime=InterruptedRuntime()
        ).synchronize("nlab")
    partial = await documents()
    assert partial["pages/1/content.md"].title == "Intermediate title"
    assert "pages/2/content.md" in partial
    assert "pages/4/content.md" not in partial
    assert "pages/5/content.md" not in partial
    assert "pages/6/content.md" in partial
    assert (
        "reference: Intermediate title"
        in partial["pages/3/content.md"].chunks[0].model_text
    )
    async with session_factory() as session:
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None
        assert state.upstream_commit == completed_commit
        assert state.reconciliation_incomplete
        assert state.last_error_code == "interrupted"

    # These restorations are absent from the completed A-to-C diff, yet their
    # stored rows contain B's partial edits or deletion.
    _git(
        upstream,
        "restore",
        f"--source={completed_commit}",
        "pages/1",
        "pages/3",
        "pages/4",
    )
    _git(upstream, "rm", "-r", "pages/2")
    write_page("99", "Page 99", "Latest C edit.\n")
    _git(upstream, "add", "pages")
    _git(upstream, "commit", "-m", "Snapshot C")
    latest_commit = _git(upstream, "rev-parse", "HEAD")
    runtime = _EmbeddingRuntime()
    result = await ExternalSourceSynchronizer(
        session_factory, settings=settings, embedding_runtime=runtime
    ).synchronize("nlab")
    current = await documents()
    assert set(current) == {
        f"pages/{key}/content.md" for key in ("1", "3", "4", "6", "7", "8", "99")
    }
    for key in ("1", "3", "8"):
        path = f"pages/{key}/content.md"
        assert current[path].id == original[path].id
        assert current[path].markdown == original[path].markdown
    for key in ("6", "7", "8"):
        path = f"pages/{key}/content.md"
        assert current[path].chunks[0].id == partial[path].chunks[0].id
        assert list(current[path].chunks[0].embedding) == list(
            partial[path].chunks[0].embedding
        )
    assert all("Retain this completed change" not in text for text in runtime.texts)
    assert "Latest C edit" in current["pages/99/content.md"].markdown
    assert "reference: Page 1" in current["pages/3/content.md"].chunks[0].model_text
    assert result.current_commit == latest_commit
    async with session_factory() as session:
        assert not await ExternalSourceRepository(session).projection_stale_documents(
            "nlab"
        )
        state = await session.get(ExternalSourceSyncState, "nlab")
        assert state is not None and not state.reconciliation_incomplete
        assert state.upstream_commit == latest_commit


async def test_incremental_rename_retargets_unchanged_dependency_owner(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    upstream = tmp_path / "rename-closure-upstream"
    upstream.mkdir()
    _git(upstream, "init", "--initial-branch=main")
    _git(upstream, "config", "user.email", "sync-test@example.invalid")
    _git(upstream, "config", "user.name", "Sync Test")
    target = upstream / "pages" / "1"
    target.mkdir(parents=True)
    (target / "name").write_text("Target\n", encoding="utf-8")
    (target / "content.md").write_text("# Target\n\nBody.\n", encoding="utf-8")
    dependent = upstream / "pages" / "2"
    dependent.mkdir(parents=True)
    (dependent / "name").write_text("Dependent\n", encoding="utf-8")
    (dependent / "content.md").write_text("See [[Target]].\n", encoding="utf-8")
    _git(upstream, "add", "pages")
    _git(upstream, "commit", "-m", "Initial dependency")

    settings = Settings(
        _env_file=None,
        external_source_corpora_dir=tmp_path / "rename-closure-workspaces",
        external_source_nlab_repository_url=upstream.as_uri(),
        external_source_nlab_branch="main",
        pgvector_dimensions=1024,
    )
    await ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(),
    ).synchronize("nlab")

    _git(upstream, "mv", "pages/1", "pages/3")
    _git(upstream, "commit", "-m", "Rename target page")
    runtime = _EmbeddingRuntime()
    result = await ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=runtime,
    ).synchronize("nlab")

    assert result.deleted_documents == 1
    assert result.changed_documents == 2
    assert runtime.calls == 1
    async with session_factory() as session:
        repository = ExternalSourceRepository(session)
        assert await repository.get_document("nlab", "pages/1/content.md") is None
        assert await repository.get_document("nlab", "pages/3/content.md") is not None
        assert await repository.document_references("nlab", "pages/2/content.md") == (
            {"source": "nlab", "article": "pages/3/content.md"},
        )


async def test_stacks_manifest_update_parses_only_changed_tag_owner(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream = tmp_path / "stacks-owner-upstream"
    upstream.mkdir()
    _git(upstream, "init", "--initial-branch=main")
    _git(upstream, "config", "user.email", "sync-test@example.invalid")
    _git(upstream, "config", "user.name", "Sync Test")
    (upstream / "tags").mkdir()
    (upstream / "tags" / "tags").write_text(
        "Z1AB fixture-schemes-lemma-separated\nZ2CD fixture-algebra-lemma-widget\n",
        encoding="utf-8",
    )
    (upstream / "fixture-schemes.tex").write_text(
        "\\section{Fixture schemes}\n"
        "\\begin{lemma}\\label{lemma-separated}Separated.\\end{lemma}\n",
        encoding="utf-8",
    )
    (upstream / "fixture-algebra.tex").write_text(
        "\\section{Fixture algebra}\n\\begin{lemma}\\label{lemma-widget}A widget.\\end{lemma}\n",
        encoding="utf-8",
    )
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-m", "Initial Stacks subset")

    settings = Settings(
        _env_file=None,
        external_source_corpora_dir=tmp_path / "stacks-owner-workspaces",
        external_source_stacks_repository_url=upstream.as_uri(),
        external_source_stacks_branch="main",
        pgvector_dimensions=1024,
    )
    await ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(),
    ).synchronize("stacks")

    (upstream / "tags" / "tags").write_text(
        "Z3EF fixture-schemes-lemma-separated\nZ2CD fixture-algebra-lemma-widget\n",
        encoding="utf-8",
    )
    _git(upstream, "add", "tags/tags")
    _git(upstream, "commit", "-m", "Move one tag")
    parsed: list[str] = []
    parse_document = sync_module.parse_external_source_file

    def record_parse(source: str, source_key: str, raw_source: str, **kwargs):
        parsed.append(source_key)
        return parse_document(source, source_key, raw_source, **kwargs)

    monkeypatch.setattr(sync_module, "parse_external_source_file", record_parse)
    result = await ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(),
    ).synchronize("stacks")

    assert parsed == ["fixture-schemes.tex"]
    assert result.changed_documents == 1
    async with session_factory() as session:
        repository = ExternalSourceRepository(session)
        assert await repository.get_tagged_section("Z1AB") is None
        moved = await repository.get_tagged_section("Z3EF")
        assert moved is not None
        owner = await repository.get_document("stacks", "fixture-schemes.tex")
        assert owner is not None
        assert moved.document_id == owner.id
        assert owner.chunks
        assert all(chunk.display_markdown.strip() for chunk in owner.chunks)


async def test_stacks_chapter_addition_reparses_previous_manifest_owner(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream = tmp_path / "stacks-owner-move-upstream"
    upstream.mkdir()
    _git(upstream, "init", "--initial-branch=main")
    _git(upstream, "config", "user.email", "sync-test@example.invalid")
    _git(upstream, "config", "user.name", "Sync Test")
    (upstream / "tags").mkdir()
    (upstream / "tags" / "tags").write_text("Z1AB foo-bar-lemma\n", encoding="utf-8")
    (upstream / "foo.tex").write_text(
        "\\section{Foo}\n\\begin{lemma}\\label{bar-lemma}Old owner.\\end{lemma}\n",
        encoding="utf-8",
    )
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-m", "Initial longest available owner")

    settings = Settings(
        _env_file=None,
        external_source_corpora_dir=tmp_path / "stacks-owner-move-workspaces",
        external_source_stacks_repository_url=upstream.as_uri(),
        external_source_stacks_branch="main",
        pgvector_dimensions=1024,
    )
    await ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(),
    ).synchronize("stacks")

    (upstream / "foo-bar.tex").write_text(
        "\\section{Foo Bar}\n\\begin{lemma}\\label{lemma}New owner.\\end{lemma}\n",
        encoding="utf-8",
    )
    _git(upstream, "add", "foo-bar.tex")
    _git(upstream, "commit", "-m", "Add longer matching chapter stem")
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
    result = await ExternalSourceSynchronizer(
        session_factory,
        settings=settings,
        embedding_runtime=_EmbeddingRuntime(),
    ).synchronize("stacks")

    assert parsed == ["foo-bar.tex", "foo.tex"]
    assert identity_scans == ["foo-bar.tex", "foo.tex"]
    assert result.changed_documents == 2
    assert result.identity_discovery == (
        sync_module.ExternalSourceIdentityDiscoveryDiagnostics(
            candidate_count=2,
            full_parser_invocation_count=2,
            identity_scan_invocation_count=2,
        ),
    )
    async with session_factory() as session:
        repository = ExternalSourceRepository(session)
        tagged = await repository.get_tagged_section("Z1AB")
        new_owner = await repository.get_document("stacks", "foo-bar.tex")
        old_owner = await repository.get_document("stacks", "foo.tex")
        assert tagged is not None and new_owner is not None and old_owner is not None
        assert tagged.document_id == new_owner.id
        assert all(section.tag is None for section in old_owner.sections)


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
        database_url="postgresql+asyncpg://test:test@127.0.0.1:1/unused_test",
        external_source_corpora_dir=tmp_path / "workspaces-cross-corpus",
        external_source_nlab_repository_url=upstream.as_uri(),
        external_source_nlab_branch="main",
        pgvector_dimensions=1024,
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
            .options(selectinload(ExternalSourceDocument.reference_edges))
        )
        assert document is not None
        edges = {
            (edge.target_source, edge.target_source_key): edge
            for edge in document.reference_edges
        }
        assert set(edges) == {
            ("wikipedia", "Zeta_widget_(fixture)"),
            ("stacks", "fixture-schemes.tex"),
        }
        assert edges[("wikipedia", "Zeta_widget_(fixture)")].target_section_key == (
            definition.key
        )
        assert (
            edges[("stacks", "fixture-schemes.tex")].target_section_key
            == tagged_section.key
        )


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

    synchronizer = ExternalSourceSynchronizer(
        session_factory,
        settings=Settings(_env_file=None),
        embedding_runtime=_EmbeddingRuntime(),
    )
    incoming = await synchronizer._discover_incoming_reference_catalog(
        ExternalSourceReferenceCatalog(),
        _Workspace(),  # type: ignore[arg-type]
        sync_module.ExternalSourceUpdatePlan(
            source=ExternalSource.NLAB,
            previous_commit=None,
            current_commit="prepared",
            changed_source_keys=(source_key,),
        ),
        (source_key,),
        (),
        metrics=sync_module._SyncMetrics(),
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
