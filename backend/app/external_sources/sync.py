"""Incremental shallow-git synchronization for nLab and Stacks."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
import logging
from pathlib import Path, PurePosixPath
import re
import subprocess
from typing import Protocol
from uuid import UUID

from sqlalchemy import or_, select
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
    identity_projection_catalog_identities,
    stored_reference_catalog,
)
from app.external_sources.chunking import (
    build_external_source_chunks,
    external_source_search_omission_policy,
)
from app.external_sources.contracts import (
    ExternalSourceChunkingConfig,
    ExternalSourceIdentityProjection,
    ParsedExternalSourceDocument,
)
from app.external_sources.indexing import (
    ExternalSourceDocumentPreparation,
    ExternalSourceEmbeddingDiagnostics,
    ExternalSourcePublicationExpectation,
    ExternalSourcePipelineMigration,
    ExternalSourcePipelineRevisions,
    ExternalSourcePublicationRaceError,
    RETAINED_DEVELOPMENT_PIPELINE_V2_FINGERPRINT,
    external_source_content_hash,
    external_source_document_is_fresh,
    external_source_index_fingerprint,
    external_source_pipeline_migration,
    external_source_pipeline_revisions,
    external_source_preparation_group_admission,
    external_source_publication_expectation,
    prepare_external_source_documents,
    publish_external_source_projection_metadata,
    publish_prepared_external_source_document,
    translate_retained_development_v2_fingerprint,
)
from app.external_sources.models import (
    ExternalSource,
    ExternalSourceDocument,
    ExternalSourceProjectionStale,
    ExternalSourceSection,
    ExternalSourceSyncState,
)
from app.external_sources.parsing import (
    discover_external_source_identities,
    parse_external_source_file,
)
from app.external_sources.repository import ExternalSourceRepository
from app.external_sources.stored_projection import (
    StoredProjectionOverTarget,
    StoredProjectionRunResult,
    display_only_chunk_projection as _display_only_chunk_projection,  # noqa: F401
    migrate_stored_projection,
    preparation_group_bounds,
    repair_stored_dependencies_pass,
    reusable_chunk_embeddings,
    reusable_chunk_embeddings as _reusable_chunk_embeddings,  # noqa: F401
    stored_dependency_inputs_are_compatible,
)
from app.external_sources.references import (
    ExternalSourceReferenceCatalog,
    resolved_projection_fingerprint,
    resolve_document_links,
)
from app.rag.embeddings import EmbeddingRuntime
from app.settings.external_sources import ExternalSourceSettingsService


_SOURCE_SYNC_LOCKS = {source: asyncio.Lock() for source in ExternalSource}
_MAX_GIT_OUTPUT_CHARS = 8 * 1024 * 1024
logger = logging.getLogger(__name__)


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
    deleted_source_keys: tuple[str, ...] = ()
    stacks_tags: dict[str, str] | None = None
    previous_stacks_tags: dict[str, str] | None = None
    diff_base_available: bool = True
    rebuild: bool = False


@dataclass(frozen=True, slots=True)
class ExternalSourceSyncResult:
    source: ExternalSource
    previous_commit: str | None
    current_commit: str
    changed_documents: int
    deleted_documents: int
    rebuilt: bool = False
    parsed_documents: int = 0
    retained_chunks: int = 0
    vectors_reused: int = 0
    vectors_computed: int = 0
    inference_call_count: int = 0
    requested_vector_count: int = 0
    effective_batch_sizes: tuple[int, ...] = ()
    oversized_single_item_batches: int = 0
    over_target_singletons: tuple[StoredProjectionOverTarget, ...] = ()
    identity_discovery: tuple[ExternalSourceIdentityDiscoveryDiagnostics, ...] = ()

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
    parsed_documents: int = 0
    retained_chunks: int = 0
    vectors_reused: int = 0
    vectors_computed: int = 0
    inference_call_count: int = 0
    requested_vector_count: int = 0
    effective_batch_sizes: tuple[int, ...] = ()
    oversized_single_item_batches: int = 0
    over_target_singletons: tuple[StoredProjectionOverTarget, ...] = ()
    identity_discovery: tuple[ExternalSourceIdentityDiscoveryDiagnostics, ...] = ()


@dataclass(frozen=True, slots=True)
class ExternalSourceIdentityDiscoveryDiagnostics:
    """Content-free resource diagnostics for one complete-catalog discovery pass."""

    candidate_count: int
    full_parser_invocation_count: int
    identity_scan_invocation_count: int


@dataclass(slots=True)
class _SyncMetrics:
    parsed_documents: int = 0
    retained_chunks: int = 0
    vectors_reused: int = 0
    vectors_computed: int = 0
    inference_call_count: int = 0
    requested_vector_count: int = 0
    effective_batch_sizes: list[int] = field(default_factory=list)
    oversized_single_item_batches: int = 0
    over_target_singletons: list[StoredProjectionOverTarget] = field(
        default_factory=list
    )
    full_parser_invocation_count: int = 0
    identity_scan_invocation_count: int = 0
    identity_discovery: list[ExternalSourceIdentityDiscoveryDiagnostics] = field(
        default_factory=list
    )


@dataclass(frozen=True, slots=True)
class _DocumentPublicationCandidate:
    document: ParsedExternalSourceDocument
    preparation: ExternalSourceDocumentPreparation | None
    expected_existing: ExternalSourcePublicationExpectation | None
    observed_stale_generation: int | None


@dataclass(frozen=True, slots=True)
class _UnresolvedDocumentInput:
    document: ParsedExternalSourceDocument
    title: str | None
    stacks_tags: dict[str, str] | None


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
        if (
            previous_commit is not None
            and checkpoint.diff_base_available
            and not rebuild
        ):
            return self.incremental(checkpoint)
        return self.enumerate(checkpoint)

    def remote_head(self) -> str:
        """Resolve the configured branch without fetching or hydrating a checkout."""

        output = self._run_command(
            (
                "git",
                "ls-remote",
                "--heads",
                self.spec.repository_url,
                f"refs/heads/{self.spec.branch}",
            ),
            cwd=None,
            timeout=self.timeout_seconds,
        )
        rows = [line.split() for line in output.splitlines() if line.strip()]
        if len(rows) != 1 or len(rows[0]) != 2:
            raise RuntimeError("Git remote branch did not resolve to one commit.")
        commit, reference = rows[0]
        if reference != f"refs/heads/{self.spec.branch}":
            raise RuntimeError("Git remote returned an unexpected branch reference.")
        _require_commit_hash(commit)
        return commit.lower()

    def prepare_checkpoint(
        self, previous_commit: str | None, *, rebuild: bool = False
    ) -> ExternalSourceUpdatePlan:
        """Fetch and verify one checkpoint without enumerating its manifest."""

        self._fetch()
        current_commit = self._git("rev-parse", "FETCH_HEAD").strip()
        _require_commit_hash(current_commit)

        diff_base_available = True
        if previous_commit is not None:
            try:
                _require_commit_hash(previous_commit)
            except ValueError:
                diff_base_available = False
            else:
                diff_base_available = self._retain_commit(previous_commit)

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
            diff_base_available=diff_base_available,
            rebuild=rebuild,
        )

    def incremental(
        self, checkpoint: ExternalSourceUpdatePlan
    ) -> ExternalSourceUpdatePlan:
        """Build a rename-aware document plan without enumerating either tree."""

        previous_commit = checkpoint.previous_commit
        if previous_commit is None or not checkpoint.diff_base_available:
            raise RuntimeError("Incremental planning requires a retained diff base.")
        _require_commit_hash(previous_commit)
        _require_commit_hash(checkpoint.current_commit)
        changed: set[str] = set()
        deleted: set[str] = set()
        manifest_changed = False
        fields = iter(
            self._git(
                "diff",
                "--name-status",
                "-z",
                "-M",
                previous_commit,
                checkpoint.current_commit,
                "--",
            ).split("\0")
        )
        for status in fields:
            if not status:
                continue
            kind = status[:1]
            if kind in {"R", "C"}:
                old_path = next(fields, "")
                new_path = next(fields, "")
                if not old_path or not new_path:
                    raise RuntimeError("Git returned a truncated rename record.")
                old_key = _source_key_for_path(self.spec.source, old_path)
                new_key = _source_key_for_path(self.spec.source, new_path)
                if old_key is not None:
                    deleted.add(old_key)
                if new_key is not None:
                    changed.add(new_key)
                manifest_changed = (
                    manifest_changed
                    or _is_authoritative_manifest(self.spec.source, old_path)
                    or _is_authoritative_manifest(self.spec.source, new_path)
                )
                continue
            path = next(fields, "")
            if not path:
                raise RuntimeError("Git returned a truncated changed-path record.")
            manifest_changed = manifest_changed or _is_authoritative_manifest(
                self.spec.source, path
            )
            source_key = _source_key_for_path(self.spec.source, path)
            if source_key is None:
                continue
            if kind == "D":
                deleted.add(source_key)
            else:
                changed.add(source_key)
        # A remove/add pair for the same logical key is a modification, not deletion.
        deleted.difference_update(changed)

        stacks_tags = None
        previous_stacks_tags = None
        if self.spec.source is ExternalSource.STACKS and (
            manifest_changed or changed or deleted
        ):
            stacks_tags = _parse_stacks_tags(
                self.read_blob(checkpoint.current_commit, "tags/tags")
            )
            previous_stacks_tags = (
                _parse_stacks_tags(self._read_object_blob(previous_commit, "tags/tags"))
                if manifest_changed
                else dict(stacks_tags)
            )
        return ExternalSourceUpdatePlan(
            source=checkpoint.source,
            previous_commit=previous_commit,
            current_commit=checkpoint.current_commit,
            changed_source_keys=tuple(sorted(changed)),
            deleted_source_keys=tuple(sorted(deleted)),
            stacks_tags=stacks_tags,
            previous_stacks_tags=previous_stacks_tags,
            diff_base_available=True,
            rebuild=False,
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
        """Read the pinned Git blob bytes without following checkout symlinks."""

        _require_commit_hash(commit)
        _require_safe_source_key(source_key)
        if commit != self._prepared_commit:
            raise RuntimeError(
                "External-source file read does not match the prepared upstream commit."
            )
        return self._read_object_blob(commit, source_key)

    def blob_id(self, commit: str, source_key: str) -> str:
        """Return the verified Git object identity for one admitted source input."""

        _require_commit_hash(commit)
        _require_safe_source_key(source_key)
        if commit != self._prepared_commit:
            raise RuntimeError(
                "External-source blob identity does not match the prepared commit."
            )
        object_id = self._git("rev-parse", f"{commit}:{source_key}").strip()
        _require_object_hash(object_id)
        return object_id.lower()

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
        paths = self._git("ls-tree", "-rz", "--name-only", commit).split("\0")
        return tuple(
            source_key
            for path in paths
            if (source_key := _source_key_for_path(self.spec.source, path)) is not None
        )

    def _retain_commit(self, commit: str) -> bool:
        if self._has_commit(commit):
            return True
        try:
            self._git("fetch", "--depth=1", "origin", commit)
        except Exception:
            return False
        return self._has_commit(commit)

    def _has_commit(self, commit: str) -> bool:
        try:
            self._git("cat-file", "-e", f"{commit}^{{commit}}")
        except Exception:
            return False
        return True

    def _read_object_blob(self, commit: str, source_key: str) -> str:
        _require_commit_hash(commit)
        _require_safe_source_key(source_key)
        return self._git("show", f"{commit}:{source_key}")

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
                result = await self._synchronize_admitted_locked(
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
        return result

    async def migrate_retained_development_v2(
        self, source: ExternalSource | str
    ) -> ExternalSourceSyncResult:
        """Run the bounded pre-release v2-to-v1 stored-snapshot migration."""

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
            state = await session.get(ExternalSourceSyncState, source_value.value)
            if (
                state is None
                or state.upstream_commit is None
                or state.reconciliation_incomplete
                or state.completed_index_fingerprint
                not in {
                    RETAINED_DEVELOPMENT_PIPELINE_V2_FINGERPRINT,
                    external_source_index_fingerprint(self.settings),
                }
            ):
                raise RuntimeError(
                    "Retained development migration preflight state is not exact."
                )
            checkpoint = state.upstream_commit
            lease_token = await ExternalSourceSyncStateService(session).acquire_lease(
                source_value.value
            )
            if lease_token is None:
                raise ExternalSourceLeaseLostError(
                    f"A sync already owns {source_value.value}."
                )
            await session.commit()

        metrics = _SyncMetrics()
        async with _SOURCE_SYNC_LOCKS[source_value]:
            try:
                revisions = translate_retained_development_v2_fingerprint(
                    RETAINED_DEVELOPMENT_PIPELINE_V2_FINGERPRINT, self.settings
                )
                stored_result = await migrate_stored_projection(
                    self.session_factory,
                    source=source_value,
                    revisions=revisions,
                    migration=ExternalSourcePipelineMigration(
                        parser=False,
                        resolution=False,
                        model_projection=False,
                        display=True,
                        embeddings=False,
                    ),
                    lease_token=lease_token,
                    preference_version=preference.preference_version,
                    settings=self.settings,
                    embedding_runtime=self.embedding_runtime,
                    heartbeat=lambda: self._heartbeat_and_require_preference(
                        source_value, lease_token, preference.preference_version
                    ),
                    expected_prior_fingerprint=(
                        RETAINED_DEVELOPMENT_PIPELINE_V2_FINGERPRINT
                    ),
                    retained_v2=True,
                    report_over_target=lambda item: self._report_over_target(
                        source_value, item, metrics
                    ),
                )
                _accumulate_stored_projection_result(metrics, stored_result)
                changed_documents = stored_result.changed_documents
                await self._record_projection_success(
                    source_value,
                    lease_token,
                    preference_version=preference.preference_version,
                    index_fingerprint=revisions.serialize(),
                )
            except ExternalSourcePreferenceChanged:
                await self._record_stopped(source_value, lease_token)
                raise
            except ExternalSourceLeaseLostError:
                raise
            except Exception:
                await self._record_failure(source_value, lease_token)
                raise
        return ExternalSourceSyncResult(
            source_value,
            checkpoint,
            checkpoint,
            changed_documents,
            0,
            parsed_documents=metrics.parsed_documents,
            retained_chunks=metrics.retained_chunks,
            vectors_reused=metrics.vectors_reused,
            vectors_computed=metrics.vectors_computed,
            inference_call_count=metrics.inference_call_count,
            requested_vector_count=metrics.requested_vector_count,
            effective_batch_sizes=tuple(metrics.effective_batch_sizes),
            oversized_single_item_batches=metrics.oversized_single_item_batches,
            over_target_singletons=tuple(metrics.over_target_singletons),
        )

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
        metrics = _SyncMetrics()
        async with self.session_factory() as read_session:
            repository = ExternalSourceRepository(read_session)
            previous_commit = await repository.current_commit(source)
            state = await read_session.get(ExternalSourceSyncState, source.value)
            pending_stale = dict(await repository.projection_stale_documents(source))

        revisions = external_source_pipeline_revisions(self.settings)
        index_fingerprint = external_source_index_fingerprint(self.settings)
        migration = external_source_pipeline_migration(
            state.completed_index_fingerprint if state is not None else None,
            self.settings,
        )

        stored_projection_migration = bool(
            state is not None
            and previous_commit is not None
            and not state.reconciliation_incomplete
            and not force_rebuild
            and not migration.parser
            and not migration.resolution
            and (
                migration.model_projection or migration.display or migration.embeddings
            )
        )
        if stored_projection_migration:
            assert previous_commit is not None
            assert state is not None
            assert state.completed_index_fingerprint is not None
            self._report_progress(source, stage="migrating-projection", metrics=metrics)
            stored_result = await migrate_stored_projection(
                self.session_factory,
                source=source,
                revisions=revisions,
                migration=migration,
                settings=self.settings,
                embedding_runtime=self.embedding_runtime,
                lease_token=lease_token,
                preference_version=preference_version,
                heartbeat=lambda: self._heartbeat_and_require_preference(
                    source, lease_token, preference_version
                ),
                expected_prior_fingerprint=state.completed_index_fingerprint,
                report_over_target=lambda item: self._report_over_target(
                    source, item, metrics
                ),
            )
            _accumulate_stored_projection_result(metrics, stored_result)
            changed_documents = stored_result.changed_documents
            await self._record_projection_success(
                source,
                lease_token,
                preference_version=preference_version,
                index_fingerprint=index_fingerprint,
            )
            self._report_progress(source, stage="current", metrics=metrics)
            return ExternalSourceSyncResult(
                source,
                previous_commit,
                previous_commit,
                changed_documents,
                0,
                parsed_documents=metrics.parsed_documents,
                retained_chunks=metrics.retained_chunks,
                vectors_reused=metrics.vectors_reused,
                vectors_computed=metrics.vectors_computed,
                inference_call_count=metrics.inference_call_count,
                requested_vector_count=metrics.requested_vector_count,
                effective_batch_sizes=tuple(metrics.effective_batch_sizes),
                oversized_single_item_batches=metrics.oversized_single_item_batches,
                over_target_singletons=tuple(metrics.over_target_singletons),
            )

        stored_dependency_repair = bool(
            state is not None
            and previous_commit is not None
            and not state.reconciliation_incomplete
            and not force_rebuild
            and pending_stale
            and not any(
                (
                    migration.parser,
                    migration.resolution,
                    migration.model_projection,
                    migration.display,
                    migration.embeddings,
                )
            )
            and await stored_dependency_inputs_are_compatible(
                self.session_factory,
                source,
                tuple(pending_stale),
                index_fingerprint=index_fingerprint,
            )
        )
        if stored_dependency_repair:
            assert previous_commit is not None
            changed_documents = await self._repair_stored_dependencies(
                source,
                initial_stale=pending_stale,
                revisions=revisions,
                lease_token=lease_token,
                preference_version=preference_version,
                metrics=metrics,
            )
            self._report_progress(source, stage="current", metrics=metrics)
            return ExternalSourceSyncResult(
                source,
                previous_commit,
                previous_commit,
                changed_documents,
                0,
                parsed_documents=metrics.parsed_documents,
                retained_chunks=metrics.retained_chunks,
                vectors_reused=metrics.vectors_reused,
                vectors_computed=metrics.vectors_computed,
                inference_call_count=metrics.inference_call_count,
                requested_vector_count=metrics.requested_vector_count,
                effective_batch_sizes=tuple(metrics.effective_batch_sizes),
                oversized_single_item_batches=metrics.oversized_single_item_batches,
                over_target_singletons=tuple(metrics.over_target_singletons),
            )

        workspace = self._workspace(source)
        # A branch-head probe avoids even fetching/checking out the corpus for the
        # overwhelmingly common no-change case.  Test/legacy workspaces without the
        # probe retain the preparation path below.
        remote_head = getattr(workspace, "remote_head", None)
        if (
            remote_head is not None
            and previous_commit is not None
            and state is not None
            and not state.reconciliation_incomplete
            and not force_rebuild
            and not pending_stale
            and not any(
                (
                    migration.parser,
                    migration.resolution,
                    migration.model_projection,
                    migration.display,
                    migration.embeddings,
                )
            )
        ):
            candidate_commit = await asyncio.to_thread(remote_head)
            if candidate_commit == previous_commit:
                settled = await self._record_success(
                    source,
                    lease_token,
                    previous_commit,
                    preference_version=preference_version,
                    index_fingerprint=index_fingerprint,
                )
                if settled:
                    self._report_progress(source, stage="current")
                    return ExternalSourceSyncResult(
                        source, previous_commit, previous_commit, 0, 0
                    )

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

        full_reconciliation = bool(
            force_rebuild
            or previous_commit is None
            or state is None
            or state.reconciliation_incomplete
            or migration.requires_source_enumeration
            or not checkpoint_plan.diff_base_available
        )
        if full_reconciliation:
            await self._mark_reconciliation_started(
                source, lease_token, preference_version
            )
            if fallback_plan is not None:
                plan = fallback_plan
            else:
                plan = await asyncio.to_thread(workspace.enumerate, checkpoint_plan)
        else:
            incremental = getattr(workspace, "incremental", None)
            if checkpoint_plan.current_commit != previous_commit:
                if incremental is None:
                    # Compatibility workspaces return their already expanded plan.
                    if fallback_plan is None:
                        await self._mark_reconciliation_started(
                            source, lease_token, preference_version
                        )
                        full_reconciliation = True
                        plan = await asyncio.to_thread(
                            workspace.enumerate, checkpoint_plan
                        )
                    else:
                        full_reconciliation = True
                        plan = fallback_plan
                else:
                    plan = await asyncio.to_thread(incremental, checkpoint_plan)
            else:
                plan = ExternalSourceUpdatePlan(
                    source=checkpoint_plan.source,
                    previous_commit=checkpoint_plan.previous_commit,
                    current_commit=checkpoint_plan.current_commit,
                    changed_source_keys=(),
                )

        chunking_config = ExternalSourceChunkingConfig(
            soft_min_chars=self.settings.external_source_chunk_soft_min_chars,
            soft_max_chars=self.settings.external_source_chunk_soft_max_chars,
        )
        async with self.session_factory() as read_session:
            stored_keys = set(
                await read_session.scalars(
                    select(ExternalSourceDocument.source_key).where(
                        ExternalSourceDocument.source == source.value
                    )
                )
            )
            fingerprint_mismatches = set(
                await read_session.scalars(
                    select(ExternalSourceDocument.source_key).where(
                        ExternalSourceDocument.source == source.value,
                        or_(
                            ExternalSourceDocument.index_fingerprint.is_(None),
                            ExternalSourceDocument.index_fingerprint
                            != index_fingerprint,
                        ),
                    )
                )
            )
        changed_keys = set(plan.changed_source_keys)
        deleted_keys = (
            stored_keys - changed_keys
            if full_reconciliation
            else set(plan.deleted_source_keys)
        )
        candidate_keys = (stored_keys - deleted_keys) | changed_keys
        owned_stacks_tags = _owned_stacks_tags(
            plan.stacks_tags or {}, tuple(sorted(candidate_keys))
        )
        if plan.source is ExternalSource.STACKS and plan.stacks_tags is not None:
            previous_owned = _owned_stacks_tags(
                plan.previous_stacks_tags or {}, tuple(sorted(stored_keys))
            )
            previous_by_label = {
                label: (owner, tag) for owner, label, tag in previous_owned
            }
            candidate_by_label = {
                label: (owner, tag) for owner, label, tag in owned_stacks_tags
            }
            changed_labels = {
                label
                for label in set(previous_by_label) | set(candidate_by_label)
                if previous_by_label.get(label) != candidate_by_label.get(label)
            }
            changed_keys.update(
                owner
                for owner, label, _tag in (*previous_owned, *owned_stacks_tags)
                if label in changed_labels
            )

        stale_generations = pending_stale
        changed_keys.update(stale_generations)
        changed_keys.update(fingerprint_mismatches)
        changed_keys.difference_update(deleted_keys)
        self._report_progress(
            source,
            stage="diff-candidates",
            total_documents=len(changed_keys) + len(deleted_keys),
        )
        published = 0
        deleted_count = 0
        processed_generations: dict[str, int] = {}
        first_batch = True
        while True:
            batch_keys = tuple(sorted(changed_keys))
            excluded = {
                (source.value, source_key)
                for source_key in set(batch_keys) | deleted_keys
            }
            async with self.session_factory() as read_session:
                reference_catalog = await stored_reference_catalog(
                    read_session,
                    exclude_source=(
                        source if full_reconciliation and first_batch else None
                    ),
                    exclude_documents=(
                        None if full_reconciliation and first_batch else excluded
                    ),
                )

            discovery_diagnostic_index: int | None = None
            parser_count_after_discovery = metrics.full_parser_invocation_count
            if batch_keys:
                reference_catalog = await self._discover_incoming_reference_catalog(
                    reference_catalog,
                    workspace,
                    plan,
                    batch_keys,
                    owned_stacks_tags,
                    metrics=metrics,
                )
                discovery_diagnostic_index = len(metrics.identity_discovery) - 1
                parser_count_after_discovery = metrics.full_parser_invocation_count

            total = len(deleted_keys) + len(batch_keys)
            completed = 0
            for source_key in sorted(deleted_keys):
                await self._publish_removal(
                    source,
                    source_key,
                    lease_token=lease_token,
                    preference_version=preference_version,
                    observed_stale_generation=stale_generations.get(source_key),
                )
                deleted_count += 1
                completed += 1
                self._report_apply_progress(
                    source,
                    completed,
                    total,
                    rebuilding=plan.rebuild,
                    metrics=metrics,
                )
            deleted_keys.clear()

            preparation_group: list[_DocumentPublicationCandidate] = []
            for source_key in batch_keys:
                unresolved_input = await self._read_unresolved_document_input(
                    workspace,
                    plan,
                    source_key,
                    owned_stacks_tags=owned_stacks_tags,
                    metrics=metrics,
                )
                candidate = await self._prepare_unresolved_publication_candidate(
                    unresolved_input,
                    workspace=workspace,
                    plan=plan,
                    reference_catalog=reference_catalog,
                    revisions=revisions,
                    chunking_config=chunking_config,
                    lease_token=lease_token,
                    preference_version=preference_version,
                    observed_stale_generation=stale_generations.get(source_key),
                    force_rebuild=force_rebuild,
                )
                if candidate.preparation is None:
                    if preparation_group:
                        published += await self._publish_preparation_group(
                            plan.source,
                            preparation_group,
                            lease_token=lease_token,
                            preference_version=preference_version,
                            metrics=metrics,
                        )
                        processed_generations.update(
                            {
                                item.document.source_key: generation
                                for item in preparation_group
                                if (generation := item.observed_stale_generation)
                                is not None
                            }
                        )
                        completed += len(preparation_group)
                        preparation_group.clear()
                    await publish_external_source_projection_metadata(
                        self.session_factory,
                        candidate.document,
                        source=plan.source.value,
                        lease_token=lease_token,
                        preference_version=preference_version,
                        observed_stale_generation=candidate.observed_stale_generation,
                    )
                    if candidate.observed_stale_generation is not None:
                        processed_generations[source_key] = (
                            candidate.observed_stale_generation
                        )
                    completed += 1
                    self._report_apply_progress(
                        source,
                        completed,
                        total,
                        rebuilding=plan.rebuild,
                        metrics=metrics,
                    )
                else:
                    admission = self._preparation_group_admission(
                        preparation_group, candidate
                    )
                    if admission.flush_before:
                        # Release rejected chunks/vectors while the current group is
                        # embedded, but retain its one bounded unresolved parse so
                        # the boundary document never needs to be parsed twice.
                        del candidate
                        published += await self._publish_preparation_group(
                            plan.source,
                            preparation_group,
                            lease_token=lease_token,
                            preference_version=preference_version,
                            metrics=metrics,
                        )
                        processed_generations.update(
                            {
                                item.document.source_key: generation
                                for item in preparation_group
                                if (generation := item.observed_stale_generation)
                                is not None
                            }
                        )
                        completed += len(preparation_group)
                        preparation_group.clear()
                        self._report_apply_progress(
                            source,
                            completed,
                            total,
                            rebuilding=plan.rebuild,
                            metrics=metrics,
                        )
                        candidate = (
                            await self._prepare_unresolved_publication_candidate(
                                unresolved_input,
                                workspace=workspace,
                                plan=plan,
                                reference_catalog=reference_catalog,
                                revisions=revisions,
                                chunking_config=chunking_config,
                                lease_token=lease_token,
                                preference_version=preference_version,
                                observed_stale_generation=stale_generations.get(
                                    source_key
                                ),
                                force_rebuild=force_rebuild,
                            )
                        )
                        if candidate.preparation is None:
                            raise RuntimeError(
                                "External-source boundary candidate changed preparation "
                                "scope while rebuilding its bounded state."
                            )
                        admission = self._preparation_group_admission([], candidate)
                    preparation_group.append(candidate)
                    if admission.isolated_over_target:
                        self._report_over_target(
                            source,
                            StoredProjectionOverTarget(
                                source_key=source_key,
                                exceeded_categories=admission.exceeded_categories,
                                resources=admission.resources,
                            ),
                            metrics,
                        )
            if preparation_group:
                published += await self._publish_preparation_group(
                    plan.source,
                    preparation_group,
                    lease_token=lease_token,
                    preference_version=preference_version,
                    metrics=metrics,
                )
                processed_generations.update(
                    {
                        item.document.source_key: generation
                        for item in preparation_group
                        if (generation := item.observed_stale_generation) is not None
                    }
                )
                completed += len(preparation_group)
                self._report_apply_progress(
                    source,
                    completed,
                    total,
                    rebuilding=plan.rebuild,
                    metrics=metrics,
                )

            if discovery_diagnostic_index is not None:
                discovery_diagnostics = metrics.identity_discovery[
                    discovery_diagnostic_index
                ]
                metrics.identity_discovery[discovery_diagnostic_index] = replace(
                    discovery_diagnostics,
                    full_parser_invocation_count=(
                        discovery_diagnostics.full_parser_invocation_count
                        + metrics.full_parser_invocation_count
                        - parser_count_after_discovery
                    ),
                )
                self._report_progress(
                    source,
                    stage="identity-discovery",
                    completed_documents=len(batch_keys),
                    total_documents=len(batch_keys),
                    metrics=metrics,
                )

            first_batch = False
            async with self.session_factory() as read_session:
                current_stale = dict(
                    await ExternalSourceRepository(
                        read_session
                    ).projection_stale_documents(source)
                )
                fingerprint_mismatches = set(
                    await read_session.scalars(
                        select(ExternalSourceDocument.source_key).where(
                            ExternalSourceDocument.source == source.value,
                            or_(
                                ExternalSourceDocument.index_fingerprint.is_(None),
                                ExternalSourceDocument.index_fingerprint
                                != index_fingerprint,
                            ),
                        )
                    )
                )
            stale_generations = {
                key: generation
                for key, generation in current_stale.items()
                if processed_generations.get(key) != generation
            }
            if not stale_generations and not fingerprint_mismatches:
                settled = await self._record_success(
                    source,
                    lease_token,
                    plan.current_commit,
                    preference_version=preference_version,
                    index_fingerprint=index_fingerprint,
                )
                if settled:
                    break
            changed_keys = set(stale_generations) | fingerprint_mismatches
            self._report_progress(
                source,
                stage="dependency-closure",
                total_documents=len(changed_keys),
            )

        if not published and not deleted_count and not plan.rebuild:
            self._report_progress(source, stage="current")
        return _sync_result(
            plan, changed=published, deleted=deleted_count, metrics=metrics
        )

    async def _discover_incoming_reference_catalog(
        self,
        catalog: ExternalSourceReferenceCatalog,
        workspace: GitExternalSourceWorkspace,
        plan: ExternalSourceUpdatePlan,
        source_keys: tuple[str, ...],
        owned_stacks_tags: tuple[tuple[str, str, str], ...],
        *,
        metrics: _SyncMetrics,
    ) -> ExternalSourceReferenceCatalog:
        """Build the complete incoming catalog through lightweight discovery."""

        if not source_keys:
            return catalog
        scan_start = metrics.identity_scan_invocation_count
        for source_key in source_keys:
            projection = await self._read_identity_projection(
                workspace,
                plan,
                source_key,
                owned_stacks_tags,
            )
            metrics.identity_scan_invocation_count += 1
            for identity in identity_projection_catalog_identities(projection):
                catalog.add_identity(identity)
            del projection
        diagnostics = ExternalSourceIdentityDiscoveryDiagnostics(
            candidate_count=len(source_keys),
            full_parser_invocation_count=0,
            identity_scan_invocation_count=(
                metrics.identity_scan_invocation_count - scan_start
            ),
        )
        metrics.identity_discovery.append(diagnostics)
        return catalog

    async def _read_unresolved_document_input(
        self,
        workspace: GitExternalSourceWorkspace,
        plan: ExternalSourceUpdatePlan,
        source_key: str,
        *,
        owned_stacks_tags: tuple[tuple[str, str, str], ...],
        metrics: _SyncMetrics,
    ) -> _UnresolvedDocumentInput:
        raw_source, title, stacks_tags = await self._read_document_inputs(
            workspace, plan, source_key, owned_stacks_tags
        )
        document = parse_external_source_file(
            plan.source.value,
            source_key,
            raw_source,
            title=title,
            stacks_tags=stacks_tags,
        )
        metrics.parsed_documents += 1
        metrics.full_parser_invocation_count += 1
        return _UnresolvedDocumentInput(
            document=document,
            title=title,
            stacks_tags=stacks_tags,
        )

    async def _prepare_unresolved_publication_candidate(
        self,
        unresolved_input: _UnresolvedDocumentInput,
        *,
        workspace: GitExternalSourceWorkspace,
        plan: ExternalSourceUpdatePlan,
        reference_catalog: ExternalSourceReferenceCatalog,
        revisions: ExternalSourcePipelineRevisions,
        chunking_config: ExternalSourceChunkingConfig,
        lease_token: UUID,
        preference_version: int,
        observed_stale_generation: int | None,
        force_rebuild: bool,
    ) -> _DocumentPublicationCandidate:
        unresolved = unresolved_input.document
        document = resolve_document_links(unresolved, reference_catalog)
        return await self._prepare_document_publication(
            workspace,
            plan,
            document,
            raw_source=unresolved.raw_source,
            title=unresolved_input.title,
            stacks_tags=unresolved_input.stacks_tags,
            revisions=revisions,
            chunking_config=chunking_config,
            lease_token=lease_token,
            preference_version=preference_version,
            observed_stale_generation=observed_stale_generation,
            force_rebuild=force_rebuild,
        )

    async def _prepare_document_publication(
        self,
        workspace: GitExternalSourceWorkspace,
        plan: ExternalSourceUpdatePlan,
        document,
        *,
        raw_source: str,
        title: str | None,
        stacks_tags: dict[str, str] | None,
        revisions: ExternalSourcePipelineRevisions,
        chunking_config: ExternalSourceChunkingConfig,
        lease_token: UUID,
        preference_version: int,
        observed_stale_generation: int | None,
        force_rebuild: bool,
    ) -> _DocumentPublicationCandidate:
        await self._heartbeat_and_require_preference(
            plan.source, lease_token, preference_version
        )
        omission_policy = external_source_search_omission_policy(document)
        input_revision = await asyncio.to_thread(
            _effective_git_input_revision,
            workspace,
            plan,
            document.source_key,
            raw_source,
            title,
            stacks_tags,
            resolved_projection_fingerprint(document),
            omission_policy,
        )
        index_fingerprint = revisions.serialize()
        async with self.session_factory() as read_session:
            existing = await read_session.scalar(
                select(ExternalSourceDocument)
                .where(
                    ExternalSourceDocument.source == plan.source.value,
                    ExternalSourceDocument.source_key == document.source_key,
                )
                .options(selectinload(ExternalSourceDocument.chunks))
            )
            fresh = external_source_document_is_fresh(
                existing,
                content_hash=input_revision,
                index_fingerprint=index_fingerprint,
                allow_empty=omission_policy is not None,
            )
            chunks = (
                build_external_source_chunks(document, config=chunking_config)
                if force_rebuild or not fresh
                else ()
            )
            reusable_embeddings = (
                None
                if force_rebuild
                else reusable_chunk_embeddings(
                    existing,
                    chunks,
                    revisions,
                    expected_dimensions=self.settings.pgvector_dimensions,
                )
            )
            publication_expectation = external_source_publication_expectation(existing)
        if force_rebuild or not fresh:
            return _DocumentPublicationCandidate(
                document=document,
                preparation=ExternalSourceDocumentPreparation(
                    document=document,
                    chunks=chunks,
                    content_hash=input_revision,
                    index_fingerprint=index_fingerprint,
                    reusable_embeddings=reusable_embeddings,
                    retained_stored_vector_count=(
                        publication_expectation.stored_vector_count
                    ),
                ),
                expected_existing=publication_expectation,
                observed_stale_generation=observed_stale_generation,
            )
        return _DocumentPublicationCandidate(
            document=document,
            preparation=None,
            expected_existing=None,
            observed_stale_generation=observed_stale_generation,
        )

    async def _publish_preparation_group(
        self,
        source: ExternalSource,
        candidates: list[_DocumentPublicationCandidate],
        *,
        lease_token: UUID,
        preference_version: int,
        metrics: _SyncMetrics,
    ) -> int:
        preparations = tuple(
            candidate.preparation
            for candidate in candidates
            if candidate.preparation is not None
        )
        if len(preparations) != len(candidates):
            raise RuntimeError("External-source preparation group is incomplete.")
        result = await prepare_external_source_documents(
            preparations,
            embedding_runtime=self.embedding_runtime,
            settings=self.settings,
            between_batches=lambda: self._heartbeat_and_require_preference(
                source, lease_token, preference_version
            ),
        )
        _accumulate_embedding_diagnostics(metrics, result.diagnostics)
        publication_race: ExternalSourcePublicationRaceError | None = None
        published = 0
        for candidate, prepared in zip(candidates, result.documents, strict=True):
            if candidate.expected_existing is None:
                raise RuntimeError(
                    "External-source publication expectation is missing."
                )
            metrics.retained_chunks += len(prepared.chunks)
            metrics.vectors_reused += prepared.vectors_reused
            metrics.vectors_computed += prepared.vectors_computed
            try:
                await publish_prepared_external_source_document(
                    self.session_factory,
                    prepared,
                    source=source.value,
                    lease_token=lease_token,
                    preference_version=preference_version,
                    observed_stale_generation=candidate.observed_stale_generation,
                    expected_existing=candidate.expected_existing,
                )
            except ExternalSourcePublicationRaceError as error:
                publication_race = publication_race or error
                continue
            published += 1
        if publication_race is not None:
            # Later documents were still independently committed. Keeping the pass
            # failed preserves the old global checkpoint for a deterministic retry.
            raise publication_race
        return published

    def _preparation_group_admission(
        self,
        candidates: list[_DocumentPublicationCandidate],
        candidate: _DocumentPublicationCandidate,
    ):
        if candidate.preparation is None:
            raise RuntimeError("External-source preparation candidate is missing.")
        return external_source_preparation_group_admission(
            tuple(
                item.preparation for item in candidates if item.preparation is not None
            ),
            candidate.preparation,
            bounds=preparation_group_bounds(self.settings),
            vector_dimensions=self.settings.pgvector_dimensions,
        )

    async def _repair_stored_dependencies(
        self,
        source: ExternalSource,
        *,
        initial_stale: dict[str, int],
        revisions: ExternalSourcePipelineRevisions,
        lease_token: UUID,
        preference_version: int,
        metrics: _SyncMetrics,
    ) -> int:
        """Re-resolve durable stale owners from their PostgreSQL snapshots."""
        stale_generations = initial_stale
        changed_documents = 0
        while True:
            self._report_progress(
                source,
                stage="repairing-stored-dependencies",
                total_documents=len(stale_generations),
                metrics=metrics,
            )
            stored_result = await repair_stored_dependencies_pass(
                self.session_factory,
                source=source,
                stale_generations=stale_generations,
                revisions=revisions,
                settings=self.settings,
                embedding_runtime=self.embedding_runtime,
                lease_token=lease_token,
                preference_version=preference_version,
                heartbeat=lambda: self._heartbeat_and_require_preference(
                    source, lease_token, preference_version
                ),
                report_over_target=lambda item: self._report_over_target(
                    source, item, metrics
                ),
            )
            _accumulate_stored_projection_result(metrics, stored_result)
            changed_documents += stored_result.changed_documents
            self._report_progress(
                source,
                stage="repairing-stored-dependencies",
                completed_documents=stored_result.completed_documents,
                total_documents=len(stale_generations),
                metrics=metrics,
            )

            if await self._record_stored_dependency_success(
                source,
                lease_token,
                preference_version=preference_version,
            ):
                return changed_documents
            async with self.session_factory() as read_session:
                stale_generations = dict(
                    await ExternalSourceRepository(
                        read_session
                    ).projection_stale_documents(source)
                )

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
            stacks_tags = await self._read_stacks_identity_tags(
                plan, source_key, owned_stacks_tags
            )
        return raw_source, title, stacks_tags

    async def _read_stacks_identity_tags(
        self,
        plan: ExternalSourceUpdatePlan,
        source_key: str,
        owned_stacks_tags: tuple[tuple[str, str, str], ...],
    ) -> dict[str, str]:
        stacks_tags = _stacks_tags_for_source(owned_stacks_tags, source_key)
        if plan.stacks_tags is not None:
            return stacks_tags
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
        return {
            identity: tag
            for label, tag in rows
            if label and tag
            for identity in (label, f"{stem}-{label}")
        }

    async def _read_identity_projection(
        self,
        workspace: GitExternalSourceWorkspace,
        plan: ExternalSourceUpdatePlan,
        source_key: str,
        owned_stacks_tags: tuple[tuple[str, str, str], ...],
    ) -> ExternalSourceIdentityProjection:
        if plan.source is ExternalSource.STACKS:
            stacks_tags = await self._read_stacks_identity_tags(
                plan, source_key, owned_stacks_tags
            )
            return discover_external_source_identities(
                "stacks", source_key, stacks_tags=stacks_tags
            )
        raw_source, title, _stacks_tags = await self._read_document_inputs(
            workspace, plan, source_key, owned_stacks_tags
        )
        return discover_external_source_identities(
            "nlab", source_key, raw_source, title=title
        )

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
    ) -> bool:
        async with self.session_factory() as session:
            async with session.begin():
                repository = ExternalSourceRepository(session)
                await repository.lock_projection_publication()
                await require_current_preference(
                    session, source.value, preference_version
                )
                pending = await session.scalar(
                    select(ExternalSourceProjectionStale.owner_source_key)
                    .where(ExternalSourceProjectionStale.owner_source == source.value)
                    .limit(1)
                )
                if pending is not None:
                    return False
                if index_fingerprint is not None:
                    incomplete_document = await session.scalar(
                        select(ExternalSourceDocument.source_key)
                        .where(
                            ExternalSourceDocument.source == source.value,
                            or_(
                                ExternalSourceDocument.index_fingerprint.is_(None),
                                ExternalSourceDocument.index_fingerprint
                                != index_fingerprint,
                            ),
                        )
                        .limit(1)
                    )
                    if incomplete_document is not None:
                        return False
                await ExternalSourceSyncStateService(session).record_success(
                    source.value,
                    lease_token,
                    checkpoint,
                    index_fingerprint=index_fingerprint,
                )
                return True

    async def _record_projection_success(
        self,
        source: ExternalSource,
        lease_token: UUID,
        *,
        preference_version: int,
        index_fingerprint: str,
    ) -> None:
        """Stamp a complete local migration without advancing Git ownership."""

        async with self.session_factory() as session:
            async with session.begin():
                repository = ExternalSourceRepository(session)
                await repository.lock_projection_publication()
                await require_current_preference(
                    session, source.value, preference_version
                )
                incomplete_document = await session.scalar(
                    select(ExternalSourceDocument.source_key)
                    .where(
                        ExternalSourceDocument.source == source.value,
                        or_(
                            ExternalSourceDocument.index_fingerprint.is_(None),
                            ExternalSourceDocument.index_fingerprint
                            != index_fingerprint,
                        ),
                    )
                    .limit(1)
                )
                if incomplete_document is not None:
                    raise RuntimeError(
                        "Cannot complete a partially migrated external-source corpus."
                    )
                await ExternalSourceSyncStateService(session).record_projection_success(
                    source.value, lease_token, index_fingerprint
                )

    async def _record_stored_dependency_success(
        self,
        source: ExternalSource,
        lease_token: UUID,
        *,
        preference_version: int,
    ) -> bool:
        """Complete repair only if no newer durable generation is pending."""

        async with self.session_factory() as session:
            async with session.begin():
                repository = ExternalSourceRepository(session)
                await repository.lock_projection_publication()
                await require_current_preference(
                    session, source.value, preference_version
                )
                pending = await session.scalar(
                    select(ExternalSourceProjectionStale.owner_source_key)
                    .where(ExternalSourceProjectionStale.owner_source == source.value)
                    .limit(1)
                )
                if pending is not None:
                    return False
                await ExternalSourceSyncStateService(session).record_projection_success(
                    source.value,
                    lease_token,
                    external_source_index_fingerprint(self.settings),
                )
                return True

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
        metrics: _SyncMetrics | None = None,
    ) -> None:
        if completed == total or completed % 100 == 0:
            self._report_progress(
                source,
                stage="rebuilding" if rebuilding else "applying",
                completed_documents=completed,
                total_documents=total,
                metrics=metrics,
            )

    def _report_over_target(
        self,
        source: ExternalSource,
        diagnostic: StoredProjectionOverTarget,
        metrics: _SyncMetrics,
    ) -> None:
        metrics.over_target_singletons.append(diagnostic)
        logger.warning(
            "External-source preparation isolated over-target document "
            "source=%s source_key=%s categories=%s estimated_documents=%d "
            "estimated_input_chars=%d estimated_missing_chunks=%d "
            "estimated_vector_bytes=%d",
            source.value,
            diagnostic.source_key,
            ",".join(diagnostic.exceeded_categories),
            diagnostic.resources.documents,
            diagnostic.resources.input_chars,
            diagnostic.resources.missing_chunks,
            diagnostic.resources.estimated_vector_bytes,
        )

    def _report_progress(
        self,
        source: ExternalSource,
        *,
        stage: str,
        completed_documents: int = 0,
        total_documents: int = 0,
        metrics: _SyncMetrics | None = None,
    ) -> None:
        if self.progress_reporter is not None:
            self.progress_reporter(
                ExternalSourceSyncProgress(
                    source=source,
                    stage=stage,
                    completed_documents=completed_documents,
                    total_documents=total_documents,
                    parsed_documents=metrics.parsed_documents if metrics else 0,
                    retained_chunks=metrics.retained_chunks if metrics else 0,
                    vectors_reused=metrics.vectors_reused if metrics else 0,
                    vectors_computed=metrics.vectors_computed if metrics else 0,
                    inference_call_count=(
                        metrics.inference_call_count if metrics else 0
                    ),
                    requested_vector_count=(
                        metrics.requested_vector_count if metrics else 0
                    ),
                    effective_batch_sizes=(
                        tuple(metrics.effective_batch_sizes) if metrics else ()
                    ),
                    oversized_single_item_batches=(
                        metrics.oversized_single_item_batches if metrics else 0
                    ),
                    over_target_singletons=(
                        tuple(metrics.over_target_singletons) if metrics else ()
                    ),
                    identity_discovery=(
                        tuple(metrics.identity_discovery) if metrics else ()
                    ),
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


def _is_authoritative_manifest(source: ExternalSource, path: str) -> bool:
    return source is ExternalSource.STACKS and path == "tags/tags"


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


def _require_object_hash(value: str) -> None:
    if not re.fullmatch(r"[0-9a-fA-F]{40,64}", value):
        raise ValueError("Git returned an invalid blob object identity.")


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
        raise RuntimeError(f"Git command failed with exit code {result.returncode}.")
    if len(result.stdout) > _MAX_GIT_OUTPUT_CHARS:
        raise RuntimeError("Git command output exceeded the synchronization limit.")
    return result.stdout


def _sync_result(
    plan: ExternalSourceUpdatePlan,
    *,
    changed: int,
    deleted: int,
    metrics: _SyncMetrics | None = None,
) -> ExternalSourceSyncResult:
    stats = metrics or _SyncMetrics()
    return ExternalSourceSyncResult(
        source=plan.source,
        previous_commit=plan.previous_commit,
        current_commit=plan.current_commit,
        changed_documents=changed,
        deleted_documents=deleted,
        rebuilt=plan.rebuild,
        parsed_documents=stats.parsed_documents,
        retained_chunks=stats.retained_chunks,
        vectors_reused=stats.vectors_reused,
        vectors_computed=stats.vectors_computed,
        inference_call_count=stats.inference_call_count,
        requested_vector_count=stats.requested_vector_count,
        effective_batch_sizes=tuple(stats.effective_batch_sizes),
        oversized_single_item_batches=stats.oversized_single_item_batches,
        over_target_singletons=tuple(stats.over_target_singletons),
        identity_discovery=tuple(stats.identity_discovery),
    )


def _accumulate_embedding_diagnostics(
    metrics: _SyncMetrics, diagnostics: ExternalSourceEmbeddingDiagnostics
) -> None:
    metrics.inference_call_count += diagnostics.inference_call_count
    metrics.requested_vector_count += diagnostics.requested_vector_count
    metrics.effective_batch_sizes.extend(diagnostics.effective_batch_sizes)
    metrics.oversized_single_item_batches += diagnostics.oversized_single_item_batches


def _accumulate_stored_projection_result(
    metrics: _SyncMetrics, result: StoredProjectionRunResult
) -> None:
    metrics.retained_chunks += result.retained_chunks
    metrics.vectors_reused += result.vectors_reused
    metrics.vectors_computed += result.vectors_computed
    _accumulate_embedding_diagnostics(metrics, result.diagnostics)


def _effective_git_input_revision(
    workspace: GitExternalSourceWorkspace,
    plan: ExternalSourceUpdatePlan,
    source_key: str,
    raw_source: str,
    title: str | None,
    stacks_tags: dict[str, str] | None,
    resolved_projection: str,
    omission_policy: str | None,
) -> str:
    """Identify effective inputs from Git objects plus non-content dependencies."""

    blob_id = getattr(workspace, "blob_id", None)
    if blob_id is None:
        # Compatibility for synthetic workspaces. Production Git workspaces never
        # take this path and therefore never hash source text to rediscover changes.
        return external_source_content_hash(
            raw_source,
            title=title,
            parser_inputs={
                "stacks_tags": stacks_tags,
                "resolved_projection": resolved_projection,
                "search_omission_policy": omission_policy,
            },
        )
    object_ids = [blob_id(plan.current_commit, source_key)]
    if plan.source is ExternalSource.NLAB:
        object_ids.append(
            blob_id(
                plan.current_commit,
                str(PurePosixPath(source_key).parent / "name"),
            )
        )
    payload = {
        "git_objects": object_ids,
        "stacks_tags": sorted((stacks_tags or {}).items()),
        "resolved_projection": resolved_projection,
        "search_omission_policy": omission_policy,
    }
    return sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
