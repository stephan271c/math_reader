"""Incremental shallow-git synchronization for nLab and Stacks."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re
import subprocess
from typing import Protocol

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.references.chunking import build_reference_chunks
from app.references.contracts import ReferenceChunkingConfig
from app.references.models import ReferenceSource
from app.references.parsing import parse_reference_file
from app.references.repository import ReferenceRepository


_SOURCE_SYNC_LOCKS = {source: asyncio.Lock() for source in ReferenceSource}


@dataclass(frozen=True, slots=True)
class CorpusGitSpec:
    source: ReferenceSource
    repository_url: str
    branch: str


@dataclass(frozen=True, slots=True)
class CorpusUpdatePlan:
    source: ReferenceSource
    previous_commit: str | None
    current_commit: str
    changed_source_keys: tuple[str, ...]
    deleted_source_keys: tuple[str, ...]
    stacks_tags: dict[str, str] | None = None
    rebuild: bool = False

    @property
    def is_current(self) -> bool:
        return self.previous_commit == self.current_commit and not self.rebuild


@dataclass(frozen=True, slots=True)
class CorpusSyncResult:
    source: ReferenceSource
    previous_commit: str | None
    current_commit: str
    changed_documents: int
    deleted_documents: int
    rebuilt: bool = False

    @property
    def was_current(self) -> bool:
        return self.previous_commit == self.current_commit and not self.rebuilt


@dataclass(frozen=True, slots=True)
class CorpusSyncProgress:
    """Content-free progress suitable for a trusted local command boundary."""

    source: ReferenceSource
    stage: str
    completed_documents: int = 0
    total_documents: int = 0


class CommandRunner(Protocol):
    def __call__(
        self, arguments: tuple[str, ...], *, cwd: Path | None, timeout: float
    ) -> str: ...


class ProgressReporter(Protocol):
    def __call__(self, progress: CorpusSyncProgress) -> None: ...


class GitCorpusWorkspace:
    """Maintain one shallow checkout and read its prepared commit locally."""

    def __init__(
        self,
        *,
        root: Path,
        spec: CorpusGitSpec,
        timeout_seconds: float,
        command_runner: CommandRunner | None = None,
    ) -> None:
        self.path = root / spec.source.value
        self.spec = spec
        self.timeout_seconds = timeout_seconds
        self._run_command = command_runner or _run_git_command
        self._prepared_commit: str | None = None

    def prepare(
        self, previous_commit: str | None, *, rebuild: bool = False
    ) -> CorpusUpdatePlan:
        self._fetch()
        current_commit = self._git("rev-parse", "FETCH_HEAD").strip()
        _require_commit_hash(current_commit)

        if (
            not rebuild
            and previous_commit is not None
            and current_commit != previous_commit
        ):
            _require_commit_hash(previous_commit)
            if not self._has_commit(previous_commit):
                self._git("fetch", "--depth=1", "origin", previous_commit)

        # Checkout may hydrate an older blobless workspace. It deliberately
        # happens during preparation, before the synchronizer opens its write
        # transaction, and pins all later file reads to this local view.
        self._git("checkout", "--detach", "--force", current_commit)
        self._prepared_commit = current_commit

        if rebuild:
            stacks_tags = None
            if self.spec.source is ReferenceSource.STACKS:
                stacks_tags = _parse_stacks_tags(
                    self.read_blob(current_commit, "tags/tags")
                )
            return CorpusUpdatePlan(
                source=self.spec.source,
                previous_commit=previous_commit,
                current_commit=current_commit,
                changed_source_keys=tuple(
                    sorted(set(self._initial_paths(current_commit)))
                ),
                deleted_source_keys=(),
                stacks_tags=stacks_tags,
                rebuild=True,
            )

        if current_commit == previous_commit:
            return CorpusUpdatePlan(
                source=self.spec.source,
                previous_commit=previous_commit,
                current_commit=current_commit,
                changed_source_keys=(),
                deleted_source_keys=(),
            )

        if previous_commit is None:
            changed, deleted = self._initial_paths(current_commit), ()
            tag_manifest_changed = self.spec.source is ReferenceSource.STACKS
        else:
            changed, deleted, tag_manifest_changed = self._diff_paths(
                previous_commit, current_commit
            )

        stacks_tags = None
        if self.spec.source is ReferenceSource.STACKS:
            if tag_manifest_changed:
                # A changed label-to-tag mapping can change identities in any
                # source document, so reparse the small Stacks source corpus.
                changed = self._initial_paths(current_commit)
            stacks_tags = _parse_stacks_tags(
                self.read_blob(current_commit, "tags/tags")
            )
        return CorpusUpdatePlan(
            source=self.spec.source,
            previous_commit=previous_commit,
            current_commit=current_commit,
            changed_source_keys=tuple(sorted(set(changed))),
            deleted_source_keys=tuple(sorted(set(deleted))),
            stacks_tags=stacks_tags,
        )

    def read_blob(self, commit: str, source_key: str) -> str:
        _require_commit_hash(commit)
        _require_safe_source_key(source_key)
        if commit != self._prepared_commit:
            raise RuntimeError(
                "Reference file read does not match the prepared upstream commit."
            )
        root = self.path.resolve()
        source_path = (self.path / Path(*PurePosixPath(source_key).parts)).resolve()
        if not source_path.is_relative_to(root):
            raise ValueError("Reference source key resolves outside its workspace.")
        return source_path.read_text(encoding="utf-8")

    def _fetch(self) -> None:
        if not (self.path / ".git").is_dir():
            if self.path.exists() and any(self.path.iterdir()):
                raise RuntimeError(
                    f"Reference workspace {self.path} exists but is not a git clone."
                )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._run_command(
                (
                    "git",
                    "clone",
                    "--depth=1",
                    "--branch",
                    self.spec.branch,
                    self.spec.repository_url,
                    str(self.path),
                ),
                cwd=None,
                timeout=self.timeout_seconds,
            )
        self._git(
            "fetch",
            "--prune",
            "--depth=1",
            "origin",
            self.spec.branch,
        )

    def _initial_paths(self, commit: str) -> tuple[str, ...]:
        paths = self._git("ls-tree", "-r", "--name-only", commit).splitlines()
        return tuple(
            source_key
            for path in paths
            if (source_key := _source_key_for_path(self.spec.source, path)) is not None
        )

    def _diff_paths(
        self, previous_commit: str, current_commit: str
    ) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
        output = self._git(
            "diff",
            "--name-status",
            "--no-renames",
            previous_commit,
            current_commit,
        )
        changed: list[str] = []
        deleted: list[str] = []
        tag_manifest_changed = False
        for line in output.splitlines():
            status, separator, path = line.partition("\t")
            if not separator:
                continue
            if self.spec.source is ReferenceSource.STACKS and path == "tags/tags":
                tag_manifest_changed = True
                continue
            source_key = _source_key_for_path(self.spec.source, path)
            if source_key is None:
                continue
            (deleted if status == "D" else changed).append(source_key)
        changed_set = set(changed)
        return (
            tuple(changed_set),
            tuple(set(deleted) - changed_set),
            tag_manifest_changed,
        )

    def _has_commit(self, commit: str) -> bool:
        try:
            self._git("cat-file", "-e", f"{commit}^{{commit}}")
        except subprocess.CalledProcessError:
            return False
        return True

    def _git(self, *arguments: str) -> str:
        return self._run_command(
            ("git", *arguments), cwd=self.path, timeout=self.timeout_seconds
        )


class ReferenceCorpusSynchronizer:
    """Apply a commit diff atomically and advance sync state as the final write."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        settings: Settings,
        command_runner: CommandRunner | None = None,
        progress_reporter: ProgressReporter | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self.command_runner = command_runner
        self.progress_reporter = progress_reporter

    async def synchronize(
        self, source: ReferenceSource | str, *, rebuild: bool = False
    ) -> CorpusSyncResult:
        source_value = ReferenceSource(source)
        # The checked-out corpus view is intentionally mutable. Keep preparation
        # and every local read under one process-owned source lock so another
        # synchronizer cannot replace that view between reads.
        async with _SOURCE_SYNC_LOCKS[source_value]:
            return await self._synchronize_locked(source_value, rebuild=rebuild)

    async def _synchronize_locked(
        self, source_value: ReferenceSource, *, rebuild: bool = False
    ) -> CorpusSyncResult:
        async with self.session_factory() as read_session:
            previous_commit = await ReferenceRepository(read_session).current_commit(
                source_value
            )
        workspace = self._workspace(source_value)
        self._report_progress(source_value, stage="preparing")
        plan = await asyncio.to_thread(
            workspace.prepare, previous_commit, rebuild=rebuild
        )
        if plan.is_current:
            self._report_progress(source_value, stage="current")
            return _sync_result(plan, changed=0, deleted=0)

        chunking_config = ReferenceChunkingConfig(
            soft_min_chars=self.settings.reference_chunk_soft_min_chars,
            soft_max_chars=self.settings.reference_chunk_soft_max_chars,
        )
        total_documents = len(plan.changed_source_keys)
        if not plan.rebuild:
            total_documents += len(plan.deleted_source_keys)
        self._report_progress(
            source_value,
            stage="rebuilding" if plan.rebuild else "applying",
            total_documents=total_documents,
        )
        completed_documents = 0
        async with self.session_factory() as write_session:
            async with write_session.begin():
                repository = ReferenceRepository(write_session)
                await repository.lock_and_require_commit(source_value, previous_commit)
                if plan.rebuild:
                    await repository.delete_documents_for_source(source_value)
                else:
                    for source_key in plan.deleted_source_keys:
                        await repository.delete_document(source_value, source_key)
                        completed_documents += 1
                        self._report_apply_progress(
                            source_value,
                            completed_documents,
                            total_documents,
                            rebuilding=False,
                        )
                for source_key in plan.changed_source_keys:
                    raw_source = await asyncio.to_thread(
                        workspace.read_blob, plan.current_commit, source_key
                    )
                    title = None
                    stacks_tags = plan.stacks_tags
                    if source_value is ReferenceSource.NLAB:
                        title = (
                            await asyncio.to_thread(
                                workspace.read_blob,
                                plan.current_commit,
                                str(PurePosixPath(source_key).parent / "name"),
                            )
                        ).strip()
                    elif stacks_tags is not None:
                        stacks_tags = _stacks_tags_for_source(stacks_tags, source_key)
                    document = parse_reference_file(
                        source_value.value,
                        source_key,
                        raw_source,
                        title=title,
                        stacks_tags=stacks_tags,
                    )
                    chunks = build_reference_chunks(document, config=chunking_config)
                    await repository.replace_document(document, chunks)
                    completed_documents += 1
                    self._report_apply_progress(
                        source_value,
                        completed_documents,
                        total_documents,
                        rebuilding=plan.rebuild,
                    )
                # This must stay last: transaction rollback preserves both the
                # previous corpus and its commit after any earlier failure.
                await repository.record_completed_sync(
                    source_value, plan.current_commit
                )
        return _sync_result(
            plan,
            changed=len(plan.changed_source_keys),
            deleted=len(plan.deleted_source_keys),
        )

    def _report_apply_progress(
        self,
        source: ReferenceSource,
        completed: int,
        total: int,
        *,
        rebuilding: bool,
    ) -> None:
        if completed == total or completed % 100 == 0:
            self._report_progress(
                source,
                stage="rebuilding" if rebuilding else "applying",
                completed_documents=completed,
                total_documents=total,
            )

    def _report_progress(
        self,
        source: ReferenceSource,
        *,
        stage: str,
        completed_documents: int = 0,
        total_documents: int = 0,
    ) -> None:
        if self.progress_reporter is not None:
            self.progress_reporter(
                CorpusSyncProgress(
                    source=source,
                    stage=stage,
                    completed_documents=completed_documents,
                    total_documents=total_documents,
                )
            )

    def _workspace(self, source: ReferenceSource) -> GitCorpusWorkspace:
        spec = corpus_git_specs(self.settings)[source]
        return GitCorpusWorkspace(
            root=self.settings.reference_corpora_dir,
            spec=spec,
            timeout_seconds=self.settings.reference_sync_git_timeout_seconds,
            command_runner=self.command_runner,
        )


def corpus_git_specs(settings: Settings) -> dict[ReferenceSource, CorpusGitSpec]:
    return {
        ReferenceSource.NLAB: CorpusGitSpec(
            ReferenceSource.NLAB,
            settings.reference_nlab_repository_url,
            settings.reference_nlab_branch,
        ),
        ReferenceSource.STACKS: CorpusGitSpec(
            ReferenceSource.STACKS,
            settings.reference_stacks_repository_url,
            settings.reference_stacks_branch,
        ),
    }


def _source_key_for_path(source: ReferenceSource, path: str) -> str | None:
    parsed = PurePosixPath(path)
    if source is ReferenceSource.NLAB:
        if (
            len(parsed.parts) >= 3
            and parsed.parts[0] == "pages"
            and parsed.name in {"content.md", "name"}
        ):
            return str(parsed.parent / "content.md")
        return None
    return path if parsed.suffix.casefold() == ".tex" else None


def _parse_stacks_tags(raw_manifest: str) -> dict[str, str]:
    tags: dict[str, str] = {}
    for line in raw_manifest.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("%"):
            continue
        fields = [field for field in re.split(r"[\s,:=]+", line) if field]
        if len(fields) < 2:
            continue
        first, second = fields[:2]
        if re.fullmatch(r"[0-9A-Za-z]{4}", first):
            tags[second] = first.upper()
        elif re.fullmatch(r"[0-9A-Za-z]{4}", second):
            tags[first] = second.upper()
    return tags


def _stacks_tags_for_source(tags: dict[str, str], source_key: str) -> dict[str, str]:
    """Adapt upstream full labels to labels local to one chapter source file."""

    chapter_prefix = f"{PurePosixPath(source_key).stem}-"
    adapted = dict(tags)
    adapted.update(
        {
            full_label.removeprefix(chapter_prefix): tag
            for full_label, tag in tags.items()
            if full_label.startswith(chapter_prefix)
        }
    )
    return adapted


def _require_commit_hash(value: str) -> None:
    if not re.fullmatch(r"[0-9a-fA-F]{40,64}", value):
        raise ValueError("Git returned an invalid upstream commit identity.")


def _require_safe_source_key(value: str) -> None:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "\n" in value:
        raise ValueError("Reference source key is not a safe repository-relative path.")


def _run_git_command(
    arguments: tuple[str, ...], *, cwd: Path | None, timeout: float
) -> str:
    result = subprocess.run(
        arguments,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="strict",
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode, arguments, output=result.stdout, stderr=result.stderr
        )
    return result.stdout


def _sync_result(
    plan: CorpusUpdatePlan, *, changed: int, deleted: int
) -> CorpusSyncResult:
    return CorpusSyncResult(
        source=plan.source,
        previous_commit=plan.previous_commit,
        current_commit=plan.current_commit,
        changed_documents=changed,
        deleted_documents=deleted,
        rebuilt=plan.rebuild,
    )
