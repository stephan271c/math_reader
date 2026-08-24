"""Incremental shallow-git synchronization for nLab and Stacks."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re
import subprocess
from typing import Protocol
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.external_sources.background_sync import (
    ExternalSourceLeaseLostError,
    ExternalSourcePreferenceChanged,
    ExternalSourceSyncStateService,
    require_current_preference,
)
from app.external_sources.catalog import (
    add_nlab_section_identities,
    add_stacks_tag_identity,
    stored_reference_catalog,
)
from app.external_sources.chunking import (
    build_external_source_chunks,
    external_source_search_omission_policy,
)
from app.external_sources.contracts import ExternalSourceChunkingConfig
from app.external_sources.indexing import (
    external_source_content_hash,
    external_source_document_is_fresh,
    external_source_index_fingerprint,
    prepare_external_source_document,
    publish_external_source_projection_metadata,
    publish_prepared_external_source_document,
)
from app.external_sources.models import (
    ExternalSource,
    ExternalSourceDocument,
    ExternalSourceSection,
    ExternalSourceSyncState,
)
from app.external_sources.parsing import parse_external_source_file, parse_nlab_document
from app.external_sources.repository import ExternalSourceRepository
from app.external_sources.references import (
    ExternalSourceReferenceCatalog,
    extract_nlab_link_occurrences,
    resolved_projection_fingerprint,
    resolve_document_links,
)
from app.rag.embeddings import EmbeddingRuntime
from app.settings.external_sources import ExternalSourceSettingsService


_SOURCE_SYNC_LOCKS = {source: asyncio.Lock() for source in ExternalSource}


@dataclass(frozen=True, slots=True)
class ExternalSourceGitSpec:
    source: ExternalSource
    repository_url: str
    branch: str


@dataclass(frozen=True, slots=True)
class ExternalSourceUpdatePlan:
    source: ExternalSource
    previous_commit: str | None
    current_commit: str
    changed_source_keys: tuple[str, ...]
    stacks_tags: dict[str, str] | None = None
    rebuild: bool = False


@dataclass(frozen=True, slots=True)
class ExternalSourceSyncResult:
    source: ExternalSource
    previous_commit: str | None
    current_commit: str
    changed_documents: int
    deleted_documents: int
    rebuilt: bool = False

    @property
    def was_current(self) -> bool:
        return (
            self.previous_commit == self.current_commit
            and self.changed_documents == 0
            and self.deleted_documents == 0
            and not self.rebuilt
        )


@dataclass(frozen=True, slots=True)
class ExternalSourceSyncProgress:
    """Content-free progress suitable for a trusted local command boundary."""

    source: ExternalSource
    stage: str
    completed_documents: int = 0
    total_documents: int = 0


class CommandRunner(Protocol):
    def __call__(
        self, arguments: tuple[str, ...], *, cwd: Path | None, timeout: float
    ) -> str: ...


class ProgressReporter(Protocol):
    def __call__(self, progress: ExternalSourceSyncProgress) -> None: ...


class GitExternalSourceWorkspace:
    """Maintain one shallow checkout and read its prepared commit locally."""

    def __init__(
        self,
        *,
        root: Path,
        spec: ExternalSourceGitSpec,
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
    ) -> ExternalSourceUpdatePlan:
        checkpoint = self.prepare_checkpoint(previous_commit, rebuild=rebuild)
        return self.enumerate(checkpoint)

    def prepare_checkpoint(
        self, previous_commit: str | None, *, rebuild: bool = False
    ) -> ExternalSourceUpdatePlan:
        """Fetch and verify one checkpoint without enumerating its manifest."""

        self._fetch()
        current_commit = self._git("rev-parse", "FETCH_HEAD").strip()
        _require_commit_hash(current_commit)

        # Checkout may hydrate an older blobless workspace. It deliberately
        # happens during preparation, before the synchronizer opens its write
        # transaction, and pins all later file reads to this local view.
        self._git("checkout", "--detach", "--force", current_commit)
        self._prepared_commit = current_commit

        return ExternalSourceUpdatePlan(
            source=self.spec.source,
            previous_commit=previous_commit,
            current_commit=current_commit,
            changed_source_keys=(),
            rebuild=rebuild,
        )

    def enumerate(
        self, checkpoint: ExternalSourceUpdatePlan
    ) -> ExternalSourceUpdatePlan:
        """Expand a verified checkpoint for a required full reconciliation."""

        stacks_tags = None
        if self.spec.source is ExternalSource.STACKS:
            stacks_tags = _parse_stacks_tags(
                self.read_blob(checkpoint.current_commit, "tags/tags")
            )
        return ExternalSourceUpdatePlan(
            source=self.spec.source,
            previous_commit=checkpoint.previous_commit,
            current_commit=checkpoint.current_commit,
            changed_source_keys=tuple(
                sorted(set(self._initial_paths(checkpoint.current_commit)))
            ),
            stacks_tags=stacks_tags,
            rebuild=checkpoint.rebuild,
        )

    def read_blob(self, commit: str, source_key: str) -> str:
        _require_commit_hash(commit)
        _require_safe_source_key(source_key)
        if commit != self._prepared_commit:
            raise RuntimeError(
                "External-source file read does not match the prepared upstream commit."
            )
        root = self.path.resolve()
        source_path = (self.path / Path(*PurePosixPath(source_key).parts)).resolve()
        if not source_path.is_relative_to(root):
            raise ValueError("External source key resolves outside its workspace.")
        return source_path.read_text(encoding="utf-8")

    def _fetch(self) -> None:
        if not (self.path / ".git").is_dir():
            if self.path.exists() and any(self.path.iterdir()):
                raise RuntimeError(
                    f"External-source workspace {self.path} exists but is not a git clone."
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

    def _git(self, *arguments: str) -> str:
        return self._run_command(
            ("git", *arguments), cwd=self.path, timeout=self.timeout_seconds
        )


class ExternalSourceSynchronizer:
    """Prepare corpus changes locally and publish document-sized transactions."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        settings: Settings,
        embedding_runtime: EmbeddingRuntime,
        command_runner: CommandRunner | None = None,
        progress_reporter: ProgressReporter | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self.embedding_runtime = embedding_runtime
        self.command_runner = command_runner
        self.progress_reporter = progress_reporter

    async def synchronize(
        self, source: ExternalSource | str, *, rebuild: bool = False
    ) -> ExternalSourceSyncResult:
        source_value = ExternalSource(source)
        async with self.session_factory() as session:
            preferences = {
                item.source: item
                for item in await ExternalSourceSettingsService(session).list()
            }
            preference = preferences[source_value.value]
            if not preference.enabled:
                raise ExternalSourcePreferenceChanged(
                    f"External-source preference changed for {source_value.value}."
                )
            lease_token = await ExternalSourceSyncStateService(session).acquire_lease(
                source_value.value
            )
            if lease_token is None:
                raise ExternalSourceLeaseLostError(
                    f"A sync already owns {source_value.value}."
                )
            await session.commit()
        return await self.synchronize_admitted(
            source_value,
            lease_token=lease_token,
            preference_version=preference.preference_version,
            force_rebuild=rebuild,
        )

    async def synchronize_admitted(
        self,
        source: ExternalSource | str,
        *,
        lease_token: UUID,
        preference_version: int,
        force_rebuild: bool = False,
    ) -> ExternalSourceSyncResult:
        """Run one scheduler-admitted sync with durable ownership fences."""

        source_value = ExternalSource(source)
        async with _SOURCE_SYNC_LOCKS[source_value]:
            try:
                return await self._synchronize_admitted_locked(
                    source_value,
                    lease_token=lease_token,
                    preference_version=preference_version,
                    force_rebuild=force_rebuild,
                )
            except ExternalSourcePreferenceChanged:
                await self._record_stopped(source_value, lease_token)
                raise
            except ExternalSourceLeaseLostError:
                raise
            except Exception:
                await self._record_failure(source_value, lease_token)
                raise

    async def _synchronize_admitted_locked(
        self,
        source: ExternalSource,
        *,
        lease_token: UUID,
        preference_version: int,
        force_rebuild: bool,
    ) -> ExternalSourceSyncResult:
        await self._heartbeat_and_require_preference(
            source, lease_token, preference_version
        )
        async with self.session_factory() as read_session:
            repository = ExternalSourceRepository(read_session)
            previous_commit = await repository.current_commit(source)
            state = await read_session.get(ExternalSourceSyncState, source.value)
            pending_stale = dict(await repository.projection_stale_documents(source))

        workspace = self._workspace(source)
        self._report_progress(source, stage="preparing")
        prepare_checkpoint = getattr(workspace, "prepare_checkpoint", None)
        fallback_plan: ExternalSourceUpdatePlan | None = None
        if prepare_checkpoint is None:
            fallback_plan = await asyncio.to_thread(
                workspace.prepare, previous_commit, rebuild=force_rebuild
            )
            checkpoint_plan = ExternalSourceUpdatePlan(
                source=fallback_plan.source,
                previous_commit=fallback_plan.previous_commit,
                current_commit=fallback_plan.current_commit,
                changed_source_keys=(),
                rebuild=fallback_plan.rebuild,
            )
        else:
            checkpoint_plan = await asyncio.to_thread(
                prepare_checkpoint, previous_commit, rebuild=force_rebuild
            )

        index_fingerprint = external_source_index_fingerprint(self.settings)
        full_reconciliation = bool(
            force_rebuild
            or checkpoint_plan.current_commit != previous_commit
            or state is None
            or state.reconciliation_incomplete
            or state.completed_index_fingerprint != index_fingerprint
        )
        if full_reconciliation:
            await self._mark_reconciliation_started(
                source, lease_token, preference_version
            )
            if fallback_plan is not None:
                plan = fallback_plan
            else:
                plan = await asyncio.to_thread(workspace.enumerate, checkpoint_plan)
            stale_generations = pending_stale
        else:
            async with self.session_factory() as read_session:
                stale = await ExternalSourceRepository(
                    read_session
                ).projection_stale_documents(source)
            stale_generations = dict(stale)
            plan = ExternalSourceUpdatePlan(
                source=checkpoint_plan.source,
                previous_commit=checkpoint_plan.previous_commit,
                current_commit=checkpoint_plan.current_commit,
                changed_source_keys=tuple(stale_generations),
                rebuild=False,
            )
        owned_stacks_tags = _owned_stacks_tags(
            plan.stacks_tags or {},
            plan.changed_source_keys,
        )

        chunking_config = ExternalSourceChunkingConfig(
            soft_min_chars=self.settings.external_source_chunk_soft_min_chars,
            soft_max_chars=self.settings.external_source_chunk_soft_max_chars,
        )
        async with self.session_factory() as read_session:
            reference_catalog = await stored_reference_catalog(
                read_session,
                exclude_source=source if full_reconciliation else None,
            )
            stored_keys = set(
                await read_session.scalars(
                    select(ExternalSourceDocument.source_key).where(
                        ExternalSourceDocument.source == source.value
                    )
                )
            )
        if full_reconciliation:
            reference_catalog = await asyncio.to_thread(
                self._add_incoming_reference_identities,
                reference_catalog,
                workspace,
                plan,
                owned_stacks_tags,
            )
            deleted_keys = stored_keys - set(plan.changed_source_keys)
        else:
            deleted_keys = set()

        total = len(deleted_keys) + len(plan.changed_source_keys)
        completed = 0
        published = 0
        for source_key in sorted(deleted_keys):
            await self._publish_removal(
                source,
                source_key,
                lease_token=lease_token,
                preference_version=preference_version,
                observed_stale_generation=stale_generations.get(source_key),
            )
            completed += 1
            self._report_apply_progress(
                source, completed, total, rebuilding=plan.rebuild
            )

        for source_key in plan.changed_source_keys:
            await self._heartbeat_and_require_preference(
                source, lease_token, preference_version
            )
            raw_source, title, stacks_tags = await self._read_document_inputs(
                workspace,
                plan,
                source_key,
                owned_stacks_tags,
            )
            document = parse_external_source_file(
                plan.source.value,
                source_key,
                raw_source,
                title=title,
                stacks_tags=stacks_tags,
            )
            document = resolve_document_links(document, reference_catalog)
            omission_policy = external_source_search_omission_policy(document)
            parser_inputs = {
                "stacks_tags": stacks_tags,
                "resolved_projection": resolved_projection_fingerprint(document),
            }
            if omission_policy is not None:
                # Keep ordinary document hashes stable: only pages affected by
                # this policy need their prior chunks removed.
                parser_inputs["search_omission_policy"] = omission_policy
            content_hash = external_source_content_hash(
                raw_source,
                title=title,
                parser_inputs=parser_inputs,
            )
            async with self.session_factory() as read_session:
                existing = await read_session.scalar(
                    select(ExternalSourceDocument)
                    .where(
                        ExternalSourceDocument.source == source.value,
                        ExternalSourceDocument.source_key == source_key,
                    )
                    .options(selectinload(ExternalSourceDocument.chunks))
                )
                fresh = external_source_document_is_fresh(
                    existing,
                    content_hash=content_hash,
                    index_fingerprint=index_fingerprint,
                    allow_empty=omission_policy is not None,
                )
            if force_rebuild or not fresh:
                chunks = build_external_source_chunks(document, config=chunking_config)
                prepared = await prepare_external_source_document(
                    document,
                    chunks,
                    embedding_runtime=self.embedding_runtime,
                    settings=self.settings,
                    content_hash=content_hash,
                    index_fingerprint=index_fingerprint,
                    between_batches=lambda: self._heartbeat_and_require_preference(
                        source, lease_token, preference_version
                    ),
                )
                await publish_prepared_external_source_document(
                    self.session_factory,
                    prepared,
                    source=source.value,
                    lease_token=lease_token,
                    preference_version=preference_version,
                    observed_stale_generation=stale_generations.get(source_key),
                )
                published += 1
            else:
                await publish_external_source_projection_metadata(
                    self.session_factory,
                    document,
                    source=source.value,
                    lease_token=lease_token,
                    preference_version=preference_version,
                    observed_stale_generation=stale_generations.get(source_key),
                )
            completed += 1
            self._report_apply_progress(
                source, completed, total, rebuilding=plan.rebuild
            )

        await self._record_success(
            source,
            lease_token,
            plan.current_commit,
            preference_version=preference_version,
            index_fingerprint=index_fingerprint,
        )
        if not published and not deleted_keys and not plan.rebuild:
            self._report_progress(source, stage="current")
        return _sync_result(plan, changed=published, deleted=len(deleted_keys))

    async def _read_document_inputs(
        self,
        workspace: GitExternalSourceWorkspace,
        plan: ExternalSourceUpdatePlan,
        source_key: str,
        owned_stacks_tags: tuple[tuple[str, str, str], ...],
    ) -> tuple[str, str | None, dict[str, str] | None]:
        raw_source = await asyncio.to_thread(
            workspace.read_blob, plan.current_commit, source_key
        )
        title = None
        stacks_tags = None
        if plan.source is ExternalSource.NLAB:
            title = (
                await asyncio.to_thread(
                    workspace.read_blob,
                    plan.current_commit,
                    str(PurePosixPath(source_key).parent / "name"),
                )
            ).strip()
        elif plan.source is ExternalSource.STACKS:
            stacks_tags = _stacks_tags_for_source(owned_stacks_tags, source_key)
            if not stacks_tags:
                async with self.session_factory() as session:
                    rows = await session.execute(
                        select(ExternalSourceSection.label, ExternalSourceSection.tag)
                        .join(ExternalSourceDocument)
                        .where(
                            ExternalSourceDocument.source == plan.source.value,
                            ExternalSourceDocument.source_key == source_key,
                            ExternalSourceSection.tag.is_not(None),
                        )
                    )
                stem = PurePosixPath(source_key).stem
                stacks_tags = {
                    identity: tag
                    for label, tag in rows
                    if label and tag
                    for identity in (label, f"{stem}-{label}")
                }
        return raw_source, title, stacks_tags

    def _add_incoming_reference_identities(
        self,
        catalog: ExternalSourceReferenceCatalog,
        workspace: GitExternalSourceWorkspace,
        plan: ExternalSourceUpdatePlan,
        owned_stacks_tags: tuple[tuple[str, str, str], ...],
    ) -> ExternalSourceReferenceCatalog:
        if plan.source is ExternalSource.NLAB:
            for source_key in plan.changed_source_keys:
                title = workspace.read_blob(
                    plan.current_commit,
                    str(PurePosixPath(source_key).parent / "name"),
                ).strip()
                catalog.add(
                    source="nlab",
                    lookup=title,
                    title=title,
                    source_key=source_key,
                )
                raw_source = workspace.read_blob(plan.current_commit, source_key)
                parsed = parse_nlab_document(
                    source_key,
                    raw_source,
                    title=title,
                )
                for section in parsed.sections:
                    add_nlab_section_identities(
                        catalog,
                        source_key=source_key,
                        title=title,
                        section_key=section.key,
                        section_title=section.title,
                        label=section.label,
                    )
                for occurrence in extract_nlab_link_occurrences(raw_source):
                    if occurrence.relation == "redirect_alias":
                        catalog.add(
                            source="nlab",
                            lookup=occurrence.raw_target,
                            title=title,
                            source_key=source_key,
                        )
            return catalog

        for owner, full_label, tag in owned_stacks_tags:
            add_stacks_tag_identity(
                catalog,
                source_key=owner,
                tag=tag,
                full_label=full_label,
            )
        return catalog

    async def _publish_removal(
        self,
        source: ExternalSource,
        source_key: str,
        *,
        lease_token: UUID,
        preference_version: int,
        observed_stale_generation: int | None = None,
    ) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                repository = ExternalSourceRepository(session)
                await repository.lock_projection_publication()
                await require_current_preference(
                    session, source.value, preference_version
                )
                await ExternalSourceSyncStateService(session).heartbeat(
                    source.value, lease_token
                )
                await repository.delete_document(source, source_key)
                if observed_stale_generation is not None:
                    await repository.clear_projection_stale(
                        source, source_key, observed_stale_generation
                    )

    async def _heartbeat_and_require_preference(
        self,
        source: ExternalSource,
        lease_token: UUID,
        preference_version: int,
    ) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                await require_current_preference(
                    session, source.value, preference_version
                )
                await ExternalSourceSyncStateService(session).heartbeat(
                    source.value, lease_token
                )

    async def _record_success(
        self,
        source: ExternalSource,
        lease_token: UUID,
        checkpoint: str,
        *,
        preference_version: int,
        index_fingerprint: str | None = None,
    ) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                await require_current_preference(
                    session, source.value, preference_version
                )
                await ExternalSourceSyncStateService(session).record_success(
                    source.value,
                    lease_token,
                    checkpoint,
                    index_fingerprint=index_fingerprint,
                )

    async def _mark_reconciliation_started(
        self,
        source: ExternalSource,
        lease_token: UUID,
        preference_version: int,
    ) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                await require_current_preference(
                    session, source.value, preference_version
                )
                await ExternalSourceSyncStateService(
                    session
                ).mark_reconciliation_started(source.value, lease_token)

    async def _record_failure(self, source: ExternalSource, lease_token: UUID) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                await ExternalSourceSyncStateService(session).record_failure(
                    source.value, lease_token, "sync_failed"
                )

    async def _record_stopped(self, source: ExternalSource, lease_token: UUID) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                await ExternalSourceSyncStateService(session).record_stopped(
                    source.value, lease_token, "preference_changed"
                )

    def _report_apply_progress(
        self,
        source: ExternalSource,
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
        source: ExternalSource,
        *,
        stage: str,
        completed_documents: int = 0,
        total_documents: int = 0,
    ) -> None:
        if self.progress_reporter is not None:
            self.progress_reporter(
                ExternalSourceSyncProgress(
                    source=source,
                    stage=stage,
                    completed_documents=completed_documents,
                    total_documents=total_documents,
                )
            )

    def _workspace(self, source: ExternalSource) -> GitExternalSourceWorkspace:
        spec = external_source_git_specs(self.settings)[source]
        return GitExternalSourceWorkspace(
            root=self.settings.external_source_corpora_dir,
            spec=spec,
            timeout_seconds=self.settings.external_source_sync_git_timeout_seconds,
            command_runner=self.command_runner,
        )


def external_source_git_specs(
    settings: Settings,
) -> dict[ExternalSource, ExternalSourceGitSpec]:
    return {
        ExternalSource.NLAB: ExternalSourceGitSpec(
            ExternalSource.NLAB,
            settings.external_source_nlab_repository_url,
            settings.external_source_nlab_branch,
        ),
        ExternalSource.STACKS: ExternalSourceGitSpec(
            ExternalSource.STACKS,
            settings.external_source_stacks_repository_url,
            settings.external_source_stacks_branch,
        ),
    }


def _source_key_for_path(source: ExternalSource, path: str) -> str | None:
    parsed = PurePosixPath(path)
    if source is ExternalSource.NLAB:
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


def _owned_stacks_tags(
    tags: dict[str, str],
    source_keys: tuple[str, ...],
) -> tuple[tuple[str, str, str], ...]:
    """Assign every manifest label to its one longest matching source stem."""

    source_candidates = tuple(
        sorted(
            (
                (PurePosixPath(source_key).stem, source_key)
                for source_key in source_keys
            ),
            key=lambda item: len(item[0]),
            reverse=True,
        )
    )
    return tuple(
        (owner, full_label, tag)
        for full_label, tag in tags.items()
        if (
            owner := next(
                (
                    source_key
                    for stem, source_key in source_candidates
                    if full_label.startswith(f"{stem}-")
                ),
                None,
            )
        )
        is not None
    )


def _stacks_tags_for_source(
    owned_tags: tuple[tuple[str, str, str], ...],
    source_key: str,
) -> dict[str, str]:
    """Adapt upstream full labels to labels local to one chapter source file."""

    chapter_prefix = f"{PurePosixPath(source_key).stem}-"
    adapted: dict[str, str] = {}
    for owner, full_label, tag in owned_tags:
        if owner != source_key:
            continue
        adapted[full_label] = tag
        adapted[full_label.removeprefix(chapter_prefix)] = tag
    return adapted


def _require_commit_hash(value: str) -> None:
    if not re.fullmatch(r"[0-9a-fA-F]{40,64}", value):
        raise ValueError("Git returned an invalid upstream commit identity.")


def _require_safe_source_key(value: str) -> None:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "\n" in value:
        raise ValueError("External source key is not a safe repository-relative path.")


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
    plan: ExternalSourceUpdatePlan, *, changed: int, deleted: int
) -> ExternalSourceSyncResult:
    return ExternalSourceSyncResult(
        source=plan.source,
        previous_commit=plan.previous_commit,
        current_commit=plan.current_commit,
        changed_documents=changed,
        deleted_documents=deleted,
        rebuilt=plan.rebuild,
    )
