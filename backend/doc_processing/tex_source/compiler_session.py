"""Private retained TeX compiler workspace used by one extraction pass."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from functools import partial
import math
from pathlib import Path
import shutil
import tempfile
from threading import Event
import time
from types import MappingProxyType
from typing import Literal

from doc_processing.latex_utils.references.normalization import SourceLabelKey

from . import aux_compiler as _aux_compiler_module
from .aux_compiler import (
    AuxCompilationLimits,
    TexCompilationContractError,
    AuxProcessOutcome,
    AuxProcessRunner,
    _RecorderTrace,
    _default_runner,
    _parse_aux_files,
    _rank_compile_targets,
    _recorder_evidence,
    _safe_environment,
    _source_input_snapshot,
)
from host_tool_wire.tex import (
    tex_compile_args,
    engine_independent_failure,
    tex_requests_rerun,
)

from .compile_plan import (
    TexCompileTarget,
    plan_compile_target,
)
from .source_file_policy import read_build_directives
from .contracts import TexCompilationArtifacts
from .compiler_execution import (
    TexEngine,
    TexExecutionBackend,
    TexExecutionQuery,
    TexSynctexArtifact,
)
from .synctex import (
    SynctexLimits,
    SynctexPageHints,
    SynctexProcessOutcome,
    SynctexProcessRunner,
    SynctexSourceQuery,
    _bounded_artifact,
    _bounded_source_root,
    _freeze_page_mapping,
    _parse_page_indices,
    _query_lines,
    _safe_relative_path,
    _workspace_usage,
)


class _TexCompilerCancelled(RuntimeError):
    """Private control-flow signal for cancellation of compiler work."""


@dataclass(frozen=True, slots=True)
class _PartialFinalArtifacts:
    pdf_path: Path
    synctex_path: Path
    query_spellings: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class _FinalPassPlan:
    statements: tuple[SynctexSourceQuery, ...]
    proofs: tuple[SynctexSourceQuery, ...]
    engines: tuple[TexEngine, ...]
    deadline: float


@dataclass(frozen=True, slots=True)
class _RetainedExecutionAttempt:
    artifact: TexSynctexArtifact
    queries: tuple[TexExecutionQuery, ...]
    query_owners: Mapping[str, tuple[Literal["statement", "proof"], str]]


type _FinalAttemptDisposition = Literal["success", "partial", "discard"]


def _final_attempt_disposition(
    return_code: int,
    *,
    has_partial: bool,
) -> _FinalAttemptDisposition:
    if return_code == 0:
        return "success"
    if not has_partial:
        return "partial"
    return "discard"


def _usable_final_attempt(
    outcome: AuxProcessOutcome | SynctexProcessOutcome,
    *,
    pdf_path: Path,
    synctex_path: Path,
    limits: SynctexLimits,
) -> bool:
    return (
        not outcome.timed_out
        and not outcome.runtime_unavailable
        and outcome.resource_limit is None
        and outcome.return_code is not None
        and _bounded_artifact(pdf_path, limits.max_pdf_bytes)
        and _bounded_artifact(synctex_path, limits.max_synctex_bytes)
    )


def _group_query_spellings(
    rows: Sequence[tuple[str, str]],
) -> Mapping[str, tuple[str, ...]]:
    grouped: dict[str, list[str]] = {}
    for source_file, spelling in rows:
        spellings = grouped.setdefault(source_file, [])
        if spelling not in spellings:
            spellings.append(spelling)
    return MappingProxyType(
        {source_file: tuple(spellings) for source_file, spellings in grouped.items()}
    )


class _TexCompilerSession(AbstractContextManager["_TexCompilerSession"]):
    """Own one copied source tree from AUX selection through page queries."""

    def __init__(
        self,
        source_root: Path,
        *,
        timeout_seconds: float,
        cancellation_event: Event | None,
        aux_limits: AuxCompilationLimits,
        synctex_limits: SynctexLimits,
        runner: AuxProcessRunner | SynctexProcessRunner | None,
        execution_backend: TexExecutionBackend | None,
    ) -> None:
        self._source_root = source_root
        self._timeout_seconds = timeout_seconds
        self._cancellation_event = cancellation_event
        self._aux_limits = aux_limits
        self._synctex_limits = synctex_limits
        self._runner: AuxProcessRunner | SynctexProcessRunner = (
            runner or _default_runner
        )
        self._uses_default_runner = runner is None
        self._execution_backend = execution_backend
        self._temporary_directory: tempfile.TemporaryDirectory[str] | None = None
        self._workspace: Path | None = None
        self._source_workspace: Path | None = None
        self._environment: Mapping[str, str] = {}
        self._source_snapshot: frozenset[str] = frozenset()
        self._baseline_file_count = 0
        self._baseline_bytes = 0
        self._preferred_engines: dict[str, TexEngine] = {}
        self._targets: dict[str, TexCompileTarget] = {}
        self.compilation_artifacts = TexCompilationArtifacts()

    def __enter__(self) -> "_TexCompilerSession":
        self._raise_if_cancelled()
        if not math.isfinite(self._timeout_seconds) or self._timeout_seconds <= 0:
            self.compilation_artifacts = TexCompilationArtifacts(
                warning_codes=("latex_compile_failed", "latex_static_graph_fallback")
            )
            return self
        selected_root = _bounded_source_root(self._source_root, self._synctex_limits)
        if selected_root is None:
            self.compilation_artifacts = TexCompilationArtifacts(
                warning_codes=("latex_compile_failed", "latex_static_graph_fallback")
            )
            return self
        try:
            targets = _rank_compile_targets(selected_root, self._aux_limits)
            compiler = read_build_directives(selected_root).compiler
            self._targets = {
                target.as_posix(): plan_compile_target(selected_root, target, compiler)
                for target in targets
            }
        except (OSError, ValueError):
            self.compilation_artifacts = TexCompilationArtifacts(
                warning_codes=("latex_compile_failed", "latex_static_graph_fallback")
            )
            return self
        if not targets:
            self.compilation_artifacts = TexCompilationArtifacts(
                warning_codes=("latex_static_graph_fallback",)
            )
            return self

        try:
            temporary_directory = tempfile.TemporaryDirectory(
                prefix="math_reader_tex_compiler_"
            )
        except OSError:
            self.compilation_artifacts = TexCompilationArtifacts(
                warning_codes=("latex_compile_failed", "latex_static_graph_fallback")
            )
            return self
        self._temporary_directory = temporary_directory
        try:
            workspace = Path(temporary_directory.name).resolve()
            source_workspace = workspace / "source"
            shutil.copytree(selected_root, source_workspace)
            usage = _workspace_usage(source_workspace)
            if usage is None:
                raise OSError("compiler workspace could not be measured")
            self._workspace = workspace
            self._source_workspace = source_workspace
            self._environment = _safe_environment(workspace)
            self._source_snapshot = _source_input_snapshot(source_workspace)
            self._baseline_file_count, self._baseline_bytes = usage
            self.compilation_artifacts = self._compile_aux_candidates()
            return self
        except OSError:
            temporary_directory.cleanup()
            self._temporary_directory = None
            self._workspace = None
            self._source_workspace = None
            self.compilation_artifacts = TexCompilationArtifacts(
                warning_codes=("latex_compile_failed", "latex_static_graph_fallback")
            )
            return self
        except BaseException:
            temporary_directory.cleanup()
            self._temporary_directory = None
            self._workspace = None
            self._source_workspace = None
            raise

    def __exit__(self, *exc_info: object) -> None:
        temporary_directory = self._temporary_directory
        self._temporary_directory = None
        self._workspace = None
        self._source_workspace = None
        if temporary_directory is not None:
            temporary_directory.cleanup()

    def _raise_if_cancelled(self, outcome: object | None = None) -> None:
        if (
            self._cancellation_event is not None and self._cancellation_event.is_set()
        ) or (outcome is not None and bool(getattr(outcome, "cancelled", False))):
            raise _TexCompilerCancelled()

    def _compile_aux_candidates(self) -> TexCompilationArtifacts:
        assert self._source_workspace is not None
        warning_codes: list[str] = []

        def warn(code: str) -> None:
            if code not in warning_codes:
                warning_codes.append(code)

        def result(
            *,
            labels: Mapping[SourceLabelKey, str] | None = None,
            bibliography: Mapping[str, str] | None = None,
            traced_root: str | None = None,
            traced_inputs: tuple[str, ...] = (),
        ) -> TexCompilationArtifacts:
            if traced_root is None:
                warn("latex_static_graph_fallback")
            return TexCompilationArtifacts(
                label_to_display_number=labels or {},
                bibliography_key_to_marker=bibliography or {},
                traced_root=traced_root,
                traced_inputs=traced_inputs,
                warning_codes=tuple(warning_codes),
            )

        unavailable_engines: set[str] = set()
        best_labels: Mapping[SourceLabelKey, str] = {}
        best_bibliography: Mapping[str, str] = {}
        try:
            previous_fingerprints = _aux_compiler_module._aux_file_fingerprints(
                self._source_workspace, self._aux_limits
            )
        except (OSError, TexCompilationContractError):
            previous_fingerprints = {}
            warn("latex_compile_failed")
        retained_aux_paths = frozenset(previous_fingerprints)

        for target_key, plan in self._targets.items():
            target = self._source_workspace / plan.source_file
            if not plan.engines:
                warn("latex_engine_unsupported")
            pending_engines = list(plan.engines)
            reran_declared_engine = False
            while pending_engines:
                engine = pending_engines.pop(0)
                self._raise_if_cancelled()
                if engine in unavailable_engines:
                    continue
                recorder_path = target.with_suffix(".fls")
                try:
                    recorder_path.unlink(missing_ok=True)
                    trace_cleanup_failed = False
                except OSError:
                    trace_cleanup_failed = True
                    warn("latex_trace_unusable")
                if self._execution_backend is None:
                    outcome = self._runner(
                        args=tex_compile_args(engine, target_key, synctex=False),
                        cwd=self._source_workspace,
                        environment=self._environment,
                        timeout_seconds=self._timeout_seconds,
                        termination_grace_seconds=(
                            self._aux_limits.termination_grace_seconds
                        ),
                        max_output_bytes=self._aux_limits.max_process_output_bytes,
                        cancellation_event=self._cancellation_event,
                    )
                else:
                    outcome = self._execution_backend.run_aux(
                        source_workspace=self._source_workspace,
                        target_member=target_key,
                        engine=engine,
                        timeout_seconds=self._timeout_seconds,
                        cancellation_event=self._cancellation_event,
                    )
                self._raise_if_cancelled(outcome)
                diagnostic = (
                    outcome.diagnostic
                    if isinstance(outcome, AuxProcessOutcome)
                    else outcome.output
                )
                try:
                    current_fingerprints = _aux_compiler_module._aux_file_fingerprints(
                        self._source_workspace, self._aux_limits
                    )
                except (OSError, TexCompilationContractError):
                    current_fingerprints = previous_fingerprints
                    warn("latex_compile_failed")
                changed_aux_files = {
                    relative
                    for relative, fingerprint in current_fingerprints.items()
                    if previous_fingerprints.get(relative) != fingerprint
                }
                previous_fingerprints = current_fingerprints

                if outcome.runtime_unavailable:
                    unavailable_engines.add(engine)
                    warn("latex_compile_unavailable")
                    continue
                if outcome.timed_out:
                    warn("latex_compile_timed_out")
                    continue
                if outcome.resource_limit is not None or outcome.return_code is None:
                    warn("latex_compile_failed")
                    if engine_independent_failure(diagnostic):
                        break
                    continue
                if outcome.return_code != 0:
                    warn("latex_compile_failed")
                successful = outcome.return_code == 0
                if successful:
                    self._preferred_engines.setdefault(target_key, engine)
                recorder = _RecorderTrace()
                if successful:
                    if trace_cleanup_failed:
                        recorder = _RecorderTrace(unusable=True)
                    else:
                        try:
                            recorder = _recorder_evidence(
                                recorder_path,
                                source_workspace=self._source_workspace,
                                cwd=self._source_workspace,
                                source_snapshot=self._source_snapshot,
                                compile_target=target_key,
                                limits=self._aux_limits,
                            )
                        except TexCompilationContractError:
                            recorder = _RecorderTrace(unusable=True)
                    if recorder.unusable:
                        warn("latex_trace_unusable")
                try:
                    labels, bibliography, ambiguous = _parse_aux_files(
                        self._source_workspace,
                        self._aux_limits,
                        included_paths=frozenset(changed_aux_files),
                    )
                except (OSError, TexCompilationContractError):
                    warn("latex_compile_failed")
                    if successful and recorder.inputs:
                        return result(
                            traced_root=target_key,
                            traced_inputs=recorder.inputs,
                        )
                    continue
                if ambiguous:
                    warn("latex_mapping_ambiguous")
                if successful and recorder.inputs:
                    return result(
                        labels=labels,
                        bibliography=bibliography,
                        traced_root=target_key,
                        traced_inputs=recorder.inputs,
                    )
                if labels or bibliography:
                    if (
                        not successful
                        and len(plan.engines) == 1
                        and not reran_declared_engine
                        and changed_aux_files
                        and not engine_independent_failure(diagnostic)
                        and tex_requests_rerun(diagnostic)
                    ):
                        best_labels, best_bibliography = labels, bibliography
                        pending_engines.insert(0, engine)
                        reran_declared_engine = True
                        continue
                    if (
                        successful
                        or len(plan.engines) == 1
                        or engine_independent_failure(diagnostic)
                    ):
                        return result(labels=labels, bibliography=bibliography)
                    if not best_labels and not best_bibliography:
                        best_labels, best_bibliography = labels, bibliography
                if successful or engine_independent_failure(diagnostic):
                    break

        if best_labels or best_bibliography:
            return result(labels=best_labels, bibliography=best_bibliography)
        try:
            labels, bibliography, ambiguous = _parse_aux_files(
                self._source_workspace,
                self._aux_limits,
                included_paths=retained_aux_paths,
            )
        except (OSError, TexCompilationContractError):
            warn("latex_compile_failed")
            return result()
        if ambiguous:
            warn("latex_mapping_ambiguous")
        if labels or bibliography:
            return result(labels=labels, bibliography=bibliography)
        if not warning_codes:
            warn("latex_compile_failed")
        return result()

    def query_page_hints(
        self,
        *,
        selected_root: str,
        statement_queries: Sequence[SynctexSourceQuery],
        proof_queries: Sequence[SynctexSourceQuery],
    ) -> SynctexPageHints:
        """Run the retained final pass and bounded read-only forward queries."""

        self._raise_if_cancelled()
        if self._source_workspace is None or self._workspace is None:
            return SynctexPageHints.empty()
        if not statement_queries and not proof_queries:
            return SynctexPageHints.empty()
        selected_relative = _safe_relative_path(selected_root)
        if selected_relative is None:
            return SynctexPageHints.empty()
        target = self._source_workspace / selected_relative
        if not target.is_file():
            return SynctexPageHints.empty()

        plan = self._final_pass_plan(
            selected_root=selected_root,
            statement_queries=statement_queries,
            proof_queries=proof_queries,
        )

        if self._execution_backend is not None:
            return self._query_page_hints_with_execution_backend(
                target=target,
                selected_root=selected_root,
                plan=plan,
            )

        limits = self._synctex_limits
        partial_artifacts: _PartialFinalArtifacts | None = None
        for engine in plan.engines:
            self._raise_if_cancelled()
            remaining_seconds = plan.deadline - time.monotonic()
            if remaining_seconds <= 0:
                break
            pdf_path = target.with_suffix(".pdf")
            synctex_gz_path = target.with_suffix(".synctex.gz")
            synctex_path = target.with_suffix(".synctex")
            recorder_path = target.with_suffix(".fls")
            try:
                for artifact in (
                    pdf_path,
                    synctex_gz_path,
                    synctex_path,
                    recorder_path,
                ):
                    artifact.unlink(missing_ok=True)
            except OSError:
                continue
            compile_runner = self._runner
            if self._uses_default_runner:
                compile_runner = partial(
                    _default_runner,
                    workspace_limit_root=self._source_workspace,
                    max_workspace_bytes=(
                        self._baseline_bytes + limits.max_generated_workspace_bytes
                    ),
                    max_workspace_files=(
                        self._baseline_file_count + limits.max_generated_workspace_files
                    ),
                )
            outcome = compile_runner(
                args=tex_compile_args(engine, selected_root, synctex=True),
                cwd=self._source_workspace,
                environment=self._environment,
                timeout_seconds=min(self._timeout_seconds, remaining_seconds),
                termination_grace_seconds=limits.termination_grace_seconds,
                max_output_bytes=limits.max_compile_output_bytes,
                cancellation_event=self._cancellation_event,
            )
            self._raise_if_cancelled(outcome)
            produced_synctex = (
                synctex_gz_path if synctex_gz_path.exists() else synctex_path
            )
            if not _usable_final_attempt(
                outcome,
                pdf_path=pdf_path,
                synctex_path=produced_synctex,
                limits=limits,
            ):
                continue
            assert outcome.return_code is not None
            recorder = self._final_recorder(recorder_path, target, selected_root)
            query_spellings = _group_query_spellings(recorder.query_spellings)
            disposition = _final_attempt_disposition(
                outcome.return_code,
                has_partial=partial_artifacts is not None,
            )
            if disposition == "success":
                return self._query_compiled_artifacts(
                    target=target,
                    pdf_path=pdf_path,
                    query_spellings=query_spellings,
                    statement_queries=plan.statements,
                    proof_queries=plan.proofs,
                    deadline=plan.deadline,
                )
            if disposition == "partial":
                partial_dir = self._workspace / "partial-final"
                retained_pdf = partial_dir / pdf_path.name
                retained_synctex = partial_dir / produced_synctex.name
                try:
                    partial_dir.mkdir(exist_ok=True)
                    shutil.copy2(pdf_path, retained_pdf)
                    shutil.copy2(produced_synctex, retained_synctex)
                except OSError:
                    continue
                partial_artifacts = _PartialFinalArtifacts(
                    retained_pdf,
                    retained_synctex,
                    query_spellings,
                )

        if partial_artifacts is None:
            return SynctexPageHints.empty()
        pdf_path = target.with_suffix(".pdf")
        restored_synctex = target.with_suffix(partial_artifacts.synctex_path.suffix)
        if partial_artifacts.synctex_path.name.endswith(".synctex.gz"):
            restored_synctex = target.with_suffix(".synctex.gz")
        try:
            target.with_suffix(".synctex").unlink(missing_ok=True)
            target.with_suffix(".synctex.gz").unlink(missing_ok=True)
            shutil.copy2(partial_artifacts.pdf_path, pdf_path)
            shutil.copy2(partial_artifacts.synctex_path, restored_synctex)
        except OSError:
            return SynctexPageHints.empty()
        return self._query_compiled_artifacts(
            target=target,
            pdf_path=pdf_path,
            query_spellings=partial_artifacts.query_spellings,
            statement_queries=plan.statements,
            proof_queries=plan.proofs,
            deadline=plan.deadline,
        )

    def _final_pass_plan(
        self,
        *,
        selected_root: str,
        statement_queries: Sequence[SynctexSourceQuery],
        proof_queries: Sequence[SynctexSourceQuery],
    ) -> _FinalPassPlan:
        limits = self._synctex_limits
        statements = tuple(statement_queries[: limits.max_objects])
        proofs = tuple(proof_queries[: limits.max_objects - len(statements)])
        target = self._targets.get(selected_root)
        engines: list[TexEngine] = list(target.engines) if target is not None else []
        # The DVI-only path is sufficient for AUX; PDF page hints are optional.
        engines = [engine for engine in engines if engine != "latex"]
        preferred = self._preferred_engines.get(selected_root)
        if preferred is not None and preferred in engines:
            engines.remove(preferred)
            engines.insert(0, preferred)
        return _FinalPassPlan(
            statements=statements,
            proofs=proofs,
            engines=tuple(engines),
            deadline=time.monotonic() + min(self._timeout_seconds, 20.0),
        )

    def _query_page_hints_with_execution_backend(
        self,
        *,
        target: Path,
        selected_root: str,
        plan: _FinalPassPlan,
    ) -> SynctexPageHints:
        """Compile first, select final recorder spellings here, then query them."""

        assert self._execution_backend is not None
        assert self._source_workspace is not None
        limits = self._synctex_limits
        partial: _RetainedExecutionAttempt | None = None
        try:
            for engine in plan.engines:
                self._raise_if_cancelled()
                remaining_seconds = plan.deadline - time.monotonic()
                if remaining_seconds <= 0:
                    break
                try:
                    for local_artifact in (
                        target.with_suffix(".pdf"),
                        target.with_suffix(".synctex"),
                        target.with_suffix(".synctex.gz"),
                        target.with_suffix(".fls"),
                    ):
                        local_artifact.unlink(missing_ok=True)
                except OSError:
                    continue
                compilation = self._execution_backend.compile_synctex(
                    source_workspace=self._source_workspace,
                    target_member=selected_root,
                    engine=engine,
                    timeout_seconds=min(self._timeout_seconds, remaining_seconds),
                    cancellation_event=self._cancellation_event,
                )
                artifact = compilation.artifact
                if artifact is None:
                    self._raise_if_cancelled(compilation.process)
                    continue
                retain_artifact = False
                try:
                    self._raise_if_cancelled(compilation.process)
                    pdf_path = target.with_suffix(".pdf")
                    produced_synctex = (
                        target.with_suffix(".synctex.gz")
                        if target.with_suffix(".synctex.gz").exists()
                        else target.with_suffix(".synctex")
                    )
                    if not _usable_final_attempt(
                        compilation.process,
                        pdf_path=pdf_path,
                        synctex_path=produced_synctex,
                        limits=limits,
                    ):
                        continue
                    assert compilation.process.return_code is not None
                    recorder = self._final_recorder(
                        target.with_suffix(".fls"),
                        target,
                        selected_root,
                        recorded_source_root=Path(artifact.execution_source_root),
                    )
                    transport_queries, query_owners = self._build_execution_queries(
                        _group_query_spellings(recorder.query_spellings),
                        plan.statements,
                        plan.proofs,
                    )
                    attempt = _RetainedExecutionAttempt(
                        artifact=artifact,
                        queries=transport_queries,
                        query_owners=query_owners,
                    )
                    disposition = _final_attempt_disposition(
                        compilation.process.return_code,
                        has_partial=partial is not None,
                    )
                    if disposition == "success":
                        return self._query_execution_attempt(
                            attempt=attempt,
                            deadline=plan.deadline,
                        )
                    if disposition == "partial":
                        partial = attempt
                        retain_artifact = True
                finally:
                    if not retain_artifact:
                        self._execution_backend.release_synctex(artifact)
            if partial is None:
                return SynctexPageHints.empty()
            return self._query_execution_attempt(
                attempt=partial,
                deadline=plan.deadline,
            )
        finally:
            if partial is not None:
                self._execution_backend.release_synctex(partial.artifact)

    def _query_execution_attempt(
        self,
        *,
        attempt: _RetainedExecutionAttempt,
        deadline: float,
    ) -> SynctexPageHints:
        assert self._execution_backend is not None
        if not attempt.queries:
            return SynctexPageHints.empty()
        remaining_seconds = deadline - time.monotonic()
        if remaining_seconds <= 0:
            return SynctexPageHints.empty()
        query_output = self._execution_backend.query_synctex(
            artifact=attempt.artifact,
            queries=attempt.queries,
            timeout_seconds=min(self._timeout_seconds, remaining_seconds),
            cancellation_event=self._cancellation_event,
        )
        self._raise_if_cancelled()
        statement_pages: dict[str, set[int]] = {}
        proof_pages: dict[str, set[int]] = {}
        for query_id, raw_output in query_output.items():
            owner = attempt.query_owners.get(query_id)
            if owner is None:
                continue
            page_indices = _parse_page_indices(raw_output, self._synctex_limits)
            if not page_indices:
                continue
            kind, object_id = owner
            destination = statement_pages if kind == "statement" else proof_pages
            destination.setdefault(object_id, set()).update(page_indices)
        return SynctexPageHints(
            _freeze_page_mapping(statement_pages),
            _freeze_page_mapping(proof_pages),
        )

    def _build_execution_queries(
        self,
        query_spellings: Mapping[str, tuple[str, ...]],
        statements: tuple[SynctexSourceQuery, ...],
        proofs: tuple[SynctexSourceQuery, ...],
    ) -> tuple[
        tuple[TexExecutionQuery, ...],
        Mapping[str, tuple[Literal["statement", "proof"], str]],
    ]:
        transport: list[TexExecutionQuery] = []
        owners: dict[str, tuple[Literal["statement", "proof"], str]] = {}
        groups: tuple[
            tuple[Literal["statement", "proof"], tuple[SynctexSourceQuery, ...]],
            ...,
        ] = (("statement", statements), ("proof", proofs))
        for kind, queries in groups:
            for object_index, query in enumerate(queries):
                source_relative = _safe_relative_path(query.span.source_file)
                if source_relative is None:
                    continue
                for spelling_index, spelling in enumerate(
                    query_spellings.get(query.span.source_file, ())
                ):
                    for line in _query_lines(query.span):
                        if len(transport) >= self._synctex_limits.max_queries:
                            return tuple(transport), MappingProxyType(owners)
                        query_id = f"{kind[0]}{object_index}-{spelling_index}-{line}"
                        transport.append(
                            TexExecutionQuery(
                                query_id=query_id,
                                source_member=source_relative.as_posix(),
                                recorder_spelling=spelling,
                                line=line,
                            )
                        )
                        owners[query_id] = (kind, query.object_id)
        return tuple(transport), MappingProxyType(owners)

    def _final_recorder(
        self,
        recorder_path: Path,
        target: Path,
        selected_root: str,
        *,
        recorded_source_root: Path | None = None,
    ) -> _RecorderTrace:
        assert self._source_workspace is not None
        try:
            recorder = _recorder_evidence(
                recorder_path,
                source_workspace=self._source_workspace,
                cwd=self._source_workspace,
                source_snapshot=self._source_snapshot,
                compile_target=selected_root,
                limits=self._aux_limits,
                recorded_source_root=recorded_source_root,
            )
        except TexCompilationContractError:
            recorder = _RecorderTrace(unusable=True)
        return recorder

    def _query_compiled_artifacts(
        self,
        *,
        target: Path,
        pdf_path: Path,
        query_spellings: Mapping[str, tuple[str, ...]],
        statement_queries: Sequence[SynctexSourceQuery],
        proof_queries: Sequence[SynctexSourceQuery],
        deadline: float,
    ) -> SynctexPageHints:
        assert self._source_workspace is not None
        statement_pages: dict[str, set[int]] = {}
        proof_pages: dict[str, set[int]] = {}
        query_count = 0
        spellings = dict(query_spellings)
        for queries, pages_by_id in (
            (statement_queries, statement_pages),
            (proof_queries, proof_pages),
        ):
            for query in queries:
                if query_count >= self._synctex_limits.max_queries:
                    break
                self._raise_if_cancelled()
                source_relative = _safe_relative_path(query.span.source_file)
                if source_relative is None:
                    continue
                cli_sources = spellings.get(query.span.source_file, ())
                if not cli_sources:
                    # A span not observed by the final compiler has no coherent
                    # SyncTeX source key; do not guess a host/workspace spelling.
                    continue
                for cli_source in cli_sources:
                    for line in _query_lines(query.span):
                        if query_count >= self._synctex_limits.max_queries:
                            break
                        self._raise_if_cancelled()
                        remaining_seconds = deadline - time.monotonic()
                        if remaining_seconds <= 0:
                            return SynctexPageHints.empty()
                        query_count += 1
                        outcome = self._runner(
                            args=(
                                "synctex",
                                "view",
                                "-i",
                                f"{line}:1:{cli_source}",
                                "-o",
                                pdf_path.relative_to(self._source_workspace).as_posix(),
                            ),
                            cwd=self._source_workspace,
                            environment=self._environment,
                            timeout_seconds=min(
                                self._timeout_seconds, remaining_seconds
                            ),
                            termination_grace_seconds=(
                                self._synctex_limits.termination_grace_seconds
                            ),
                            max_output_bytes=(
                                self._synctex_limits.max_query_output_bytes
                            ),
                            cancellation_event=self._cancellation_event,
                        )
                        self._raise_if_cancelled(outcome)
                        if not (
                            outcome.return_code == 0
                            and not outcome.timed_out
                            and not outcome.runtime_unavailable
                            and outcome.resource_limit is None
                            and not outcome.cancelled
                        ):
                            if (
                                outcome.runtime_unavailable
                                or outcome.timed_out
                                or outcome.resource_limit is not None
                            ):
                                return SynctexPageHints.empty()
                            continue
                        output = getattr(outcome, "output", None)
                        if output is None:
                            output = getattr(outcome, "diagnostic", "")
                        page_indices = _parse_page_indices(output, self._synctex_limits)
                        if page_indices:
                            pages_by_id.setdefault(query.object_id, set()).update(
                                page_indices
                            )
        return SynctexPageHints(
            _freeze_page_mapping(statement_pages),
            _freeze_page_mapping(proof_pages),
        )


def open_tex_compiler_session(
    source_root: Path,
    *,
    timeout_seconds: float = 45.0,
    cancellation_event: Event | None = None,
    aux_limits: AuxCompilationLimits | None = None,
    synctex_limits: SynctexLimits | None = None,
    runner: AuxProcessRunner | SynctexProcessRunner | None = None,
    execution_backend: TexExecutionBackend | None = None,
) -> _TexCompilerSession:
    """Construct the package-private compiler session context manager."""

    return _TexCompilerSession(
        source_root,
        timeout_seconds=timeout_seconds,
        cancellation_event=cancellation_event,
        aux_limits=aux_limits or AuxCompilationLimits(),
        synctex_limits=synctex_limits or SynctexLimits(),
        runner=runner,
        execution_backend=execution_backend,
    )


__all__: list[str] = []
