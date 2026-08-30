"""Fixed MinerU and TeX handlers plus capability/configuration probes."""

from __future__ import annotations

from contextlib import ExitStack
import os
from pathlib import Path, PurePosixPath
import secrets
import shutil
import stat
import tempfile
import time
from collections.abc import Callable
from typing import cast

from host_tool_wire import (
    FIXED_MANIFEST,
    FIXED_MINERU_CONTENT_LIST,
    FIXED_MINERU_MARKDOWN,
    FIXED_RESULT_ROOT,
    FIXED_TEX_ARTIFACT_ROOT,
    FIXED_TEX_QUERY_ROOT,
    JOB_ID_LENGTH,
    MAX_AUTH_TOKEN_LENGTH,
    MAX_MINERU_CONTENT_LIST_BYTES,
    MAX_MINERU_MARKDOWN_BYTES,
    MAX_TEX_QUERIES,
    MAX_SYNCTEX_QUERY_OUTPUT_BYTES,
    MAX_TEX_MEMBERS,
    MAX_TEX_PDF_BYTES,
    MAX_TEX_SYNCTEX_BYTES,
    MAX_TEX_TOTAL_BYTES,
    MAX_VERSION_OUTPUT_BYTES,
    MINERU_BOOT_PROBE_BUDGET_SECONDS,
    MINERU_BOOT_PROBE_SETTLEMENT_RESERVE_SECONDS,
    MIN_AUTH_TOKEN_LENGTH,
    version_from_output as _version_from_output,
)

from .process import (
    ActiveJob,
    MINERU_KILL_GRACE_SECONDS,
    MINERU_TERMINATION_GRACE_SECONDS,
    _mineru_environment,
    _run_process,
    _scrubbed_tex_environment,
)
from .spool import (
    MAX_TEX_RESULT_BYTES,
    MAX_TEX_RESULT_MEMBERS,
    RequestRejected,
    _admit_query_job,
    _collect_aux_artifacts,
)

from .spool import (
    _copy_retained_synctex_artifacts,
    _is_regular_file,
    _load_compile_manifest,
    _materialize_mineru_input,
    _materialize_tex_input,
    _publish_result,
    _recover_stale_spool,
    _read_regular_bounded,
    _validate_query_spelling,
)
from .types import Configuration, ConfigurationError, ToolCapability


DEFAULT_BIND = "127.0.0.1"
DEFAULT_PORT = 8765
_SAFE_PATH = "/usr/local/bin:/usr/bin:/bin"


def _run_mineru(
    configuration: Configuration, request: dict[str, object], job: ActiveJob
) -> tuple[str, str, str | None]:
    if configuration.mineru.executable is None:
        return "unavailable", "mineru_unavailable", None
    job_id = str(request["job_id"])
    deadline = time.monotonic() + float(cast(int | float, request["timeout_seconds"]))
    with (
        tempfile.TemporaryDirectory(
            prefix=f".work-{job_id}-", dir=configuration.spool_root
        ) as raw_workspace,
        ExitStack() as resources,
    ):
        workspace = Path(raw_workspace)
        source = workspace / "source.pdf"
        try:
            admitted_job = resources.enter_context(
                _materialize_mineru_input(
                    configuration,
                    job_id,
                    source,
                )
            )
        except (OSError, RequestRejected) as exc:
            code = (
                str(exc) if isinstance(exc, RequestRejected) else "source_copy_failed"
            )
            return "rejected", code, None
        output_root = workspace / "output"
        output_root.mkdir(mode=0o700)
        outcome = _run_process(
            (
                configuration.mineru.executable,
                "-p",
                str(source),
                "-o",
                str(output_root),
                "-m",
                "auto",
                "-b",
                "hybrid-engine",
                "--effort",
                "medium",
            ),
            cwd=workspace,
            environment=_mineru_environment(workspace),
            deadline=deadline,
            job=job,
            workspace_limit_root=output_root,
            max_workspace_bytes=MAX_TEX_RESULT_BYTES,
            max_workspace_files=MAX_TEX_RESULT_MEMBERS,
            termination_grace_seconds=MINERU_TERMINATION_GRACE_SECONDS,
            kill_grace_seconds=MINERU_KILL_GRACE_SECONDS,
        )
        if outcome.cancelled:
            return "cancelled", "job_cancelled", None
        if outcome.timed_out:
            return "timed_out", "deadline_exceeded", None
        if outcome.output_limited:
            return "failed", "mineru_result_too_large", None
        if outcome.returncode is None:
            return "unavailable", "mineru_unavailable", None
        if outcome.returncode != 0:
            return "failed", "mineru_failed", None
        artifact_root = output_root / "source" / "hybrid_auto"
        markdown_path = artifact_root / FIXED_MINERU_MARKDOWN.name
        content_list_path = artifact_root / FIXED_MINERU_CONTENT_LIST.name
        if not _is_regular_file(markdown_path) or not _is_regular_file(
            content_list_path
        ):
            return "failed", "mineru_result_missing", None
        if markdown_path.stat().st_size > MAX_MINERU_MARKDOWN_BYTES:
            return "failed", "mineru_result_too_large", None
        if content_list_path.stat().st_size > MAX_MINERU_CONTENT_LIST_BYTES:
            return "failed", "mineru_result_too_large", None
        try:
            markdown = _read_regular_bounded(
                markdown_path,
                max_bytes=MAX_MINERU_MARKDOWN_BYTES,
            )
            content_list = _read_regular_bounded(
                content_list_path,
                max_bytes=MAX_MINERU_CONTENT_LIST_BYTES,
            )
        except (OSError, RequestRejected):
            return "failed", "mineru_result_malformed", None
        try:
            published = job.publish_result(
                lambda: _publish_result(
                    admitted_job,
                    {
                        FIXED_MINERU_MARKDOWN.name: markdown,
                        FIXED_MINERU_CONTENT_LIST.name: content_list,
                    },
                    {
                        "operation": "mineru",
                        "status": "succeeded",
                        "artifacts": [
                            FIXED_MINERU_MARKDOWN.as_posix(),
                            FIXED_MINERU_CONTENT_LIST.as_posix(),
                        ],
                    },
                )
            )
        except (OSError, RequestRejected):
            return "failed", "result_publish_failed", None
        if not published:
            return "cancelled", "job_cancelled", None
    return "succeeded", "mineru_succeeded", FIXED_MANIFEST.as_posix()


def _run_synctex_query(
    configuration: Configuration, request: dict[str, object], job: ActiveJob
) -> tuple[str, str, str | None]:
    if configuration.synctex.executable is None:
        return "unavailable", "synctex_unavailable", None
    job_id = str(request["job_id"])
    artifact_job_id = str(request["artifact_job_id"])
    artifact_id = str(request["artifact_id"])
    target_member = str(request["target_member"])
    deadline = time.monotonic() + float(cast(int | float, request["timeout_seconds"]))
    with (
        tempfile.TemporaryDirectory(
            prefix=f".work-{job_id}-", dir=configuration.spool_root
        ) as raw_workspace,
        ExitStack() as resources,
    ):
        workspace = Path(raw_workspace)
        source_workspace = workspace / "source"
        source_workspace.mkdir(mode=0o700)
        try:
            admitted_query = resources.enter_context(
                _admit_query_job(configuration, job_id)
            )
            admitted_artifact = resources.enter_context(
                _materialize_tex_input(
                    configuration,
                    artifact_job_id,
                    source_workspace,
                    target_member=target_member,
                    allow_result=True,
                )
            )
            manifest = _load_compile_manifest(
                admitted_artifact,
                artifact_job_id=artifact_job_id,
                artifact_id=artifact_id,
                target_member=target_member,
            )
            pdf_path, _synctex_path = _copy_retained_synctex_artifacts(
                admitted_artifact,
                manifest,
                artifact_job_id=artifact_job_id,
                source_workspace=source_workspace,
                target_member=target_member,
            )
        except (OSError, RequestRejected) as exc:
            return (
                "rejected",
                (
                    str(exc)
                    if isinstance(exc, RequestRejected)
                    else "artifact_unavailable"
                ),
                None,
            )
        target = source_workspace.joinpath(*PurePosixPath(target_member).parts)
        target_cwd = target.parent
        execution_root = str(manifest["execution_source_root"])
        artifacts: dict[str, bytes] = {}
        query_descriptions: list[dict[str, object]] = []
        queries = request["queries"]
        assert isinstance(queries, list)
        for query_index, query in enumerate(queries):
            assert isinstance(query, dict)
            try:
                _validate_query_spelling(
                    query,
                    execution_source_root=execution_root,
                    target_member=target_member,
                )
            except RequestRejected as exc:
                return "rejected", str(exc), None
            source_path = source_workspace.joinpath(
                *PurePosixPath(str(query["source_member"])).parts
            )
            if not _is_regular_file(source_path):
                return "rejected", "query_source_not_found", None
            outcome = _run_process(
                (
                    configuration.synctex.executable,
                    "view",
                    "-i",
                    f"{query['line']}:1:{query['recorder_spelling']}",
                    "-o",
                    pdf_path.name,
                ),
                cwd=target_cwd,
                environment=_scrubbed_tex_environment(workspace),
                deadline=deadline,
                job=job,
                capture_limit=MAX_SYNCTEX_QUERY_OUTPUT_BYTES,
            )
            if outcome.cancelled:
                return "cancelled", "job_cancelled", None
            if outcome.timed_out:
                return "timed_out", "deadline_exceeded", None
            if outcome.output_limited:
                return "failed", "synctex_output_too_large", None
            if outcome.returncode is None:
                return "unavailable", "synctex_unavailable", None
            query_member = f"{FIXED_TEX_QUERY_ROOT.name}/{query_index:04d}.txt"
            artifacts[query_member] = outcome.output
            query_descriptions.append(
                {
                    "object_id": str(query["object_id"]),
                    "result_member": f"{FIXED_RESULT_ROOT.as_posix()}/{query_member}",
                    "return_code": outcome.returncode,
                }
            )
        try:
            published = job.publish_result(
                lambda: _publish_result(
                    admitted_query,
                    artifacts,
                    {
                        "operation": "tex",
                        "status": "succeeded",
                        "phase": "synctex_query",
                        "target_member": target_member,
                        "execution_source_root": str(source_workspace),
                        "artifact_id": artifact_id,
                        "return_code": 0,
                        "artifacts": [],
                        "queries": query_descriptions,
                    },
                )
            )
        except (OSError, RequestRejected):
            return "failed", "result_publish_failed", None
        if not published:
            return "cancelled", "job_cancelled", None
    return "succeeded", "tex_succeeded", FIXED_MANIFEST.as_posix()


def _run_tex(
    configuration: Configuration, request: dict[str, object], job: ActiveJob
) -> tuple[str, str, str | None]:
    if request["phase"] == "synctex_query":
        return _run_synctex_query(configuration, request, job)
    engine_name = str(request["engine"])
    capability = (
        configuration.pdflatex if engine_name == "pdflatex" else configuration.lualatex
    )
    if capability.executable is None:
        return "unavailable", "tex_engine_unavailable", None
    if (
        request["phase"] == "synctex_compile"
        and configuration.synctex.executable is None
    ):
        return "unavailable", "synctex_unavailable", None
    job_id = str(request["job_id"])
    deadline = time.monotonic() + float(cast(int | float, request["timeout_seconds"]))
    with (
        tempfile.TemporaryDirectory(
            prefix=f".work-{job_id}-", dir=configuration.spool_root
        ) as raw_workspace,
        ExitStack() as resources,
    ):
        workspace = Path(raw_workspace)
        source_workspace = workspace / "source"
        source_workspace.mkdir(mode=0o700)
        try:
            admitted_job = resources.enter_context(
                _materialize_tex_input(
                    configuration,
                    job_id,
                    source_workspace,
                    target_member=str(request["target_member"]),
                )
            )
        except (OSError, RequestRejected) as exc:
            code = (
                str(exc) if isinstance(exc, RequestRejected) else "source_copy_failed"
            )
            return "rejected", code, None
        target = source_workspace.joinpath(
            *PurePosixPath(str(request["target_member"])).parts
        )
        target_cwd = target.parent
        args = [
            capability.executable,
            "-interaction=nonstopmode",
            "-file-line-error",
            "-recorder",
        ]
        if request["phase"] == "aux":
            args.append("-draftmode")
        else:
            args.append("-synctex=1")
        args.extend(("-no-shell-escape", target.name))
        outcome = _run_process(
            tuple(args),
            cwd=target_cwd,
            environment=_scrubbed_tex_environment(workspace),
            deadline=deadline,
            job=job,
            workspace_limit_root=source_workspace,
            max_workspace_bytes=MAX_TEX_TOTAL_BYTES + MAX_TEX_RESULT_BYTES,
            max_workspace_files=MAX_TEX_MEMBERS + MAX_TEX_QUERIES,
        )
        if outcome.cancelled:
            return "cancelled", "job_cancelled", None
        if outcome.timed_out:
            return "timed_out", "deadline_exceeded", None
        if outcome.output_limited:
            return "failed", "tex_result_too_large", None
        if outcome.returncode is None:
            return "unavailable", "tex_engine_unavailable", None
        # TeX can produce useful AUX or SyncTeX artifacts after a non-zero exit.
        try:
            if request["phase"] == "aux":
                artifacts, artifact_descriptions = _collect_aux_artifacts(
                    source_workspace
                )
                if not artifacts:
                    return "failed", "tex_result_missing", None
                query_descriptions: list[dict[str, str]] = []
            else:
                pdf_path = target.with_suffix(".pdf")
                synctex_path = target.with_suffix(".synctex.gz")
                if not _is_regular_file(synctex_path):
                    synctex_path = target.with_suffix(".synctex")
                if not _is_regular_file(pdf_path) or not _is_regular_file(synctex_path):
                    return "failed", "tex_result_missing", None
                if pdf_path.stat().st_size > MAX_TEX_PDF_BYTES:
                    return "failed", "tex_result_too_large", None
                if synctex_path.stat().st_size > MAX_TEX_SYNCTEX_BYTES:
                    return "failed", "tex_result_too_large", None
                pdf_relative = pdf_path.relative_to(source_workspace).as_posix()
                synctex_relative = synctex_path.relative_to(source_workspace).as_posix()
                artifacts, artifact_descriptions = _collect_aux_artifacts(
                    source_workspace
                )
                artifacts.update(
                    {
                        f"{FIXED_TEX_ARTIFACT_ROOT.name}/{pdf_relative}": _read_regular_bounded(
                            pdf_path,
                            max_bytes=MAX_TEX_PDF_BYTES,
                        ),
                        f"{FIXED_TEX_ARTIFACT_ROOT.name}/{synctex_relative}": _read_regular_bounded(
                            synctex_path,
                            max_bytes=MAX_TEX_SYNCTEX_BYTES,
                        ),
                    }
                )
                artifact_descriptions.extend(
                    [
                        {
                            "kind": "pdf",
                            "source_member": pdf_relative,
                            "result_member": f"{FIXED_TEX_ARTIFACT_ROOT.as_posix()}/{pdf_relative}",
                        },
                        {
                            "kind": "synctex",
                            "source_member": synctex_relative,
                            "result_member": f"{FIXED_TEX_ARTIFACT_ROOT.as_posix()}/{synctex_relative}",
                        },
                    ]
                )
                query_descriptions = []
            artifact_id = (
                secrets.token_hex(JOB_ID_LENGTH // 2)
                if request["phase"] == "synctex_compile"
                else None
            )
            published = job.publish_result(
                lambda: _publish_result(
                    admitted_job,
                    artifacts,
                    {
                        "operation": "tex",
                        "status": "succeeded",
                        "phase": request["phase"],
                        "target_member": request["target_member"],
                        "execution_source_root": str(source_workspace),
                        "artifact_id": artifact_id,
                        "return_code": outcome.returncode,
                        "artifacts": artifact_descriptions,
                        "queries": query_descriptions,
                    },
                )
            )
        except (OSError, RequestRejected):
            return "failed", "result_publish_failed", None
        if not published:
            return "cancelled", "job_cancelled", None
    return "succeeded", "tex_succeeded", FIXED_MANIFEST.as_posix()


def _probe_tool(
    executable: str | None, *, environment: dict[str, str]
) -> ToolCapability:
    if executable is None:
        return ToolCapability(None, None)
    with tempfile.TemporaryDirectory(
        prefix="math-reader-host-tool-probe-"
    ) as workspace:
        outcome = _run_process(
            (executable, "--version"),
            cwd=Path(workspace),
            environment=environment,
            deadline=time.monotonic() + 5.0,
            capture_limit=MAX_VERSION_OUTPUT_BYTES,
        )
    version = _version_from_output(outcome.output)
    if (
        outcome.returncode != 0
        or outcome.timed_out
        or outcome.output_limited
        or version is None
    ):
        return ToolCapability(None, None)
    return ToolCapability(executable, version)


def _probe_mineru_candidate(
    executable: Path, *, environment: dict[str, str], deadline: float
) -> tuple[str, str | None]:
    if not executable.is_file():
        return "missing", None
    if not os.access(executable, os.X_OK):
        return "not_executable", None
    with tempfile.TemporaryDirectory(
        prefix="math-reader-host-tool-probe-"
    ) as workspace:
        process_deadline = max(
            time.monotonic(),
            deadline - MINERU_BOOT_PROBE_SETTLEMENT_RESERVE_SECONDS,
        )
        settlement_grace = MINERU_BOOT_PROBE_SETTLEMENT_RESERVE_SECONDS / 2.0
        outcome = _run_process(
            (str(executable), "--version"),
            cwd=Path(workspace),
            environment=environment,
            deadline=process_deadline,
            cleanup_deadline=deadline,
            capture_limit=MAX_VERSION_OUTPUT_BYTES,
            termination_grace_seconds=settlement_grace,
            kill_grace_seconds=settlement_grace,
        )
    if outcome.timed_out:
        return "probe_timed_out", None
    if outcome.output_limited:
        return "version_output_too_large", None
    if outcome.returncode is None:
        return "launch_error", None
    if outcome.returncode != 0:
        return "probe_failed", None
    version = _version_from_output(outcome.output)
    if version is None:
        return "version_unrecognized", None
    return "available", version


def _configured_mineru_candidates(
    raw_value: str, *, search_path: str | None
) -> tuple[str | None, str, tuple[Path, ...], str | None]:
    if not raw_value:
        discovered = shutil.which("mineru", path=search_path)
        if discovered is None:
            return None, "path", (), "path_not_found"
        return None, "path", (Path(discovered),), None

    selected = Path(raw_value)
    if not selected.is_absolute():
        raise ConfigurationError(
            "MATH_READER_HOST_TOOL_MINERU_PATH must be an absolute path"
        )
    if selected.is_file():
        return raw_value, "configured", (selected,), None
    if selected.is_dir():
        return (
            raw_value,
            "configured",
            tuple(
                selected / relative
                for relative in (
                    Path(".venv/bin/mineru"),
                    Path("venv/bin/mineru"),
                    Path("bin/mineru"),
                )
            ),
            None,
        )
    if selected.exists():
        return raw_value, "configured", (), "configured_path_unsupported"
    return raw_value, "configured", (), "configured_path_missing"


def _resolve_mineru(
    raw_value: str,
    *,
    search_path: str | None,
    environment: dict[str, str],
    deadline: float,
    monotonic: Callable[[], float] = time.monotonic,
) -> ToolCapability:
    configured_path, source, candidates, diagnostic = _configured_mineru_candidates(
        raw_value, search_path=search_path
    )
    attempts: list[tuple[str, str]] = []
    for candidate_index, candidate in enumerate(candidates):
        now = monotonic()
        remaining = deadline - now
        if remaining <= 0:
            diagnostic = "probe_budget_exhausted"
            break
        remaining_candidates = len(candidates) - candidate_index
        candidate_deadline = now + remaining / remaining_candidates
        outcome, version = _probe_mineru_candidate(
            candidate,
            environment=environment,
            deadline=candidate_deadline,
        )
        attempts.append((str(candidate), outcome))
        if version is not None:
            return ToolCapability(
                str(candidate),
                version,
                configured_path,
                source,
                tuple(attempts),
                None,
            )
        # An exact configured file names the only authoritative candidate. A
        # configured directory may continue through its three bounded layouts.
        if raw_value and Path(raw_value).is_file():
            break
        if monotonic() >= deadline:
            diagnostic = "probe_budget_exhausted"
            break

    if diagnostic is None:
        if not attempts:
            diagnostic = "no_supported_candidate"
        elif all(outcome == "missing" for _candidate, outcome in attempts):
            diagnostic = "no_supported_candidate"
        elif len(attempts) == 1:
            diagnostic = attempts[0][1]
        else:
            diagnostic = "no_usable_candidate"
    return ToolCapability(
        None,
        None,
        configured_path,
        source,
        tuple(attempts),
        diagnostic,
    )


def load_configuration(environment: dict[str, str] | None = None) -> Configuration:
    selected = os.environ if environment is None else environment
    bind = selected.get("MATH_READER_HOST_TOOL_BIND", DEFAULT_BIND).strip()
    if not bind or any(character.isspace() for character in bind):
        raise ConfigurationError("host-tool bind address is invalid")
    try:
        port = int(selected.get("MATH_READER_HOST_TOOL_PORT", str(DEFAULT_PORT)))
    except ValueError as exc:
        raise ConfigurationError("host-tool port is invalid") from exc
    if not 1 <= port <= 65_535:
        raise ConfigurationError("host-tool port is invalid")
    token = selected.get("MATH_READER_HOST_TOOL_TOKEN", "")
    if not MIN_AUTH_TOKEN_LENGTH <= len(token) <= MAX_AUTH_TOKEN_LENGTH or any(
        ord(character) < 0x21 or ord(character) > 0x7E for character in token
    ):
        raise ConfigurationError("host-tool authentication token is invalid")
    raw_spool = selected.get("MATH_READER_HOST_TOOL_SPOOL_ROOT", "")
    spool_root = Path(raw_spool)
    if not raw_spool or not spool_root.is_absolute():
        raise ConfigurationError("host-tool spool root must be absolute")
    spool_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory_flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        directory_flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        directory_flags |= os.O_NOFOLLOW
    try:
        spool_fd = os.open(spool_root, directory_flags)
    except OSError as exc:
        raise ConfigurationError(
            "host-tool spool root must be a real directory"
        ) from exc
    try:
        os.fchmod(spool_fd, 0o700)
        spool_info = os.fstat(spool_fd)
        if not stat.S_ISDIR(spool_info.st_mode) or spool_info.st_mode & 0o077:
            raise ConfigurationError("host-tool spool root must be private")
    finally:
        os.close(spool_fd)
    _recover_stale_spool(spool_root)

    probe_workspace = Path(tempfile.gettempdir())
    mineru_environment = {
        "PATH": selected.get("PATH", _SAFE_PATH),
        "HOME": selected.get("HOME", str(probe_workspace)),
        "TMPDIR": str(probe_workspace),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
    }
    tex_environment = _scrubbed_tex_environment(probe_workspace)
    mineru = _resolve_mineru(
        selected.get("MATH_READER_HOST_TOOL_MINERU_PATH", ""),
        search_path=selected.get("PATH"),
        environment=mineru_environment,
        deadline=time.monotonic() + MINERU_BOOT_PROBE_BUDGET_SECONDS,
    )
    pdflatex = _probe_tool(
        shutil.which("pdflatex", path=selected.get("PATH")), environment=tex_environment
    )
    lualatex = _probe_tool(
        shutil.which("lualatex", path=selected.get("PATH")), environment=tex_environment
    )
    synctex = _probe_tool(
        shutil.which("synctex", path=selected.get("PATH")), environment=tex_environment
    )
    return Configuration(
        bind, port, token, spool_root, mineru, pdflatex, lualatex, synctex
    )
