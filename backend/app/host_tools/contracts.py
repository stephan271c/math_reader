"""Versioned, operation-specific host-tool HTTP models.

HTTP carries only control metadata. Document and compiler artifacts cross the
host/container boundary through the private spool.
"""

from __future__ import annotations

from pathlib import PurePosixPath
import re
from typing import Annotated, Literal, Self, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)
from host_tool_wire import (
    AUTH_HEADER as HOST_TOOL_AUTH_HEADER,  # noqa: F401
    CANCEL_PATH as HOST_TOOL_CANCEL_PATH,  # noqa: F401
    CAPABILITIES_PATH as HOST_TOOL_CAPABILITIES_PATH,  # noqa: F401
    FIXED_MANIFEST as _FIXED_MANIFEST,
    FIXED_RESULT_ROOT as _FIXED_RESULT_ROOT,
    FIXED_TEX_ARTIFACT_ROOT as _FIXED_TEX_ARTIFACT_ROOT,
    FIXED_TEX_QUERY_ROOT as _FIXED_TEX_QUERY_ROOT,
    HEALTH_PATH as HOST_TOOL_HEALTH_PATH,  # noqa: F401
    JOB_ID_RE as _JOB_ID_RE,
    JOB_ID_PATTERN as _JOB_ID_PATTERN,
    MAX_DIAGNOSTIC_CODE_LENGTH,
    MAX_EXECUTION_SOURCE_ROOT_LENGTH,
    MAX_MINERU_TIMEOUT_SECONDS,
    MAX_RESULT_MEMBERS,
    MAX_TEX_QUERIES,
    MAX_TEX_QUERY_LINE,
    MAX_TEX_TIMEOUT_SECONDS,
    MAX_TOOL_VERSION_LENGTH,
    MINERU_PATH as HOST_TOOL_MINERU_PATH,  # noqa: F401
    OBJECT_ID_RE as _OBJECT_ID_RE,
    PROTOCOL_VERSION as HOST_TOOL_PROTOCOL_VERSION,
    TEX_PATH as HOST_TOOL_TEX_PATH,  # noqa: F401
    WireError,
    validate_recorder_spelling,
    validate_source_member as _validate_wire_source_member,
)
from host_tool_wire.mineru_discovery import (
    MAX_MINERU_ATTEMPTS,
    MAX_MINERU_PATH_LENGTH,
    MineruDiscoverySource,
    MineruProbeOutcome,
    MineruTerminalDiagnostic,
    no_attempt_diagnostic_is_valid,
    terminal_diagnostic,
)


HostToolJobId = Annotated[
    str,
    StringConstraints(pattern=_JOB_ID_RE.pattern),
]
HostToolProtocolVersion = Literal[1]
if get_args(HostToolProtocolVersion) != (HOST_TOOL_PROTOCOL_VERSION,):
    raise RuntimeError("Pydantic protocol literal drifted from the wire authority")
DiagnosticCode = Annotated[
    str,
    StringConstraints(
        pattern=rf"^[a-z][a-z0-9_]{{0,{MAX_DIAGNOSTIC_CODE_LENGTH - 1}}}$"
    ),
]
_EXECUTION_ROOT_RE = re.compile(
    rf"^.*/\.work-({_JOB_ID_PATTERN})-[A-Za-z0-9_-]+/source$"
)


def validate_source_member(value: str) -> str:
    """Admit one normalized TeX source-tree member, never a host path."""

    try:
        return _validate_wire_source_member(value)
    except WireError as exc:
        raise ValueError("source member is not an admitted relative path") from exc


def validate_result_member(value: str) -> str:
    if not value.startswith(f"{_FIXED_RESULT_ROOT.as_posix()}/"):
        raise ValueError("result member must remain beneath the fixed result root")
    validate_source_member(value)
    return value


def validate_execution_source_root(job_id: str, value: str) -> str:
    """Bind one host execution prefix to the opaque job that produced it."""

    match = _EXECUTION_ROOT_RE.fullmatch(value)
    if match is None or match.group(1) != job_id:
        raise ValueError("execution source root does not belong to the host-tool job")
    return value


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    @field_validator("protocol_version", mode="before", check_fields=False)
    @classmethod
    def _validate_protocol_version(cls, value: object) -> object:
        if type(value) is not int or value != HOST_TOOL_PROTOCOL_VERSION:
            raise ValueError("unsupported host-tool protocol version")
        return value


class ToolCapability(_StrictModel):
    available: bool
    version: str | None = Field(default=None, max_length=MAX_TOOL_VERSION_LENGTH)

    @field_validator("version")
    @classmethod
    def _version_matches_availability(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or "\n" in value or "\r" in value):
            raise ValueError("tool version must be one bounded line")
        return value

    @model_validator(mode="after")
    def _require_coherent_version(self) -> Self:
        if self.available != (self.version is not None):
            raise ValueError("tool availability and version must agree")
        return self


class MineruProbeAttempt(_StrictModel):
    candidate: str = Field(min_length=1, max_length=MAX_MINERU_PATH_LENGTH)
    diagnostic: MineruProbeOutcome


class MineruCapability(ToolCapability):
    configured_path: str | None = Field(min_length=1, max_length=MAX_MINERU_PATH_LENGTH)
    executable: str | None = Field(min_length=1, max_length=MAX_MINERU_PATH_LENGTH)
    discovery_source: MineruDiscoverySource
    attempts: tuple[MineruProbeAttempt, ...] = Field(max_length=MAX_MINERU_ATTEMPTS)
    diagnostic: MineruTerminalDiagnostic | None

    @field_validator("attempts", mode="before")
    @classmethod
    def _freeze_attempts(cls, value: object) -> object:
        if isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def _require_coherent_resolution(self) -> Self:
        if self.discovery_source == "configured" and self.configured_path is None:
            raise ValueError("configured MinerU discovery requires its input path")
        if self.discovery_source == "path" and self.configured_path is not None:
            raise ValueError("PATH MinerU discovery cannot have a configured path")
        if self.available != (self.executable is not None):
            raise ValueError("MinerU availability and executable must agree")
        if self.available != (self.diagnostic is None):
            raise ValueError("MinerU availability and diagnostic must disagree")
        if self.available and (
            not self.attempts
            or self.attempts[-1].diagnostic != "available"
            or self.attempts[-1].candidate != self.executable
            or any(attempt.diagnostic == "available" for attempt in self.attempts[:-1])
        ):
            raise ValueError("available MinerU must identify its successful candidate")
        if not self.available and any(
            attempt.diagnostic == "available" for attempt in self.attempts
        ):
            raise ValueError("unavailable MinerU cannot retain a successful attempt")
        if (
            not self.available
            and not self.attempts
            and not no_attempt_diagnostic_is_valid(
                self.discovery_source, self.diagnostic
            )
        ):
            raise ValueError(
                "MinerU terminal diagnostic disagrees with its discovery source"
            )
        if (
            not self.available
            and self.attempts
            and self.diagnostic
            not in {
                "probe_budget_exhausted",
                terminal_diagnostic(
                    [attempt.diagnostic for attempt in self.attempts],
                    directory_input=len(self.attempts) > 1,
                ),
            }
        ):
            raise ValueError("MinerU terminal diagnostic disagrees with its attempts")
        return self


def describe_mineru_capability(capability: MineruCapability) -> str:
    """Render one bounded execution-host MinerU readiness summary."""

    source = f"source={capability.discovery_source}"
    configured = (
        ""
        if capability.configured_path is None
        else f"; configured_path={capability.configured_path!r}"
    )
    if capability.available:
        return (
            f"version={capability.version}; executable={capability.executable!r}; "
            f"{source}{configured}"
        )
    attempts = "; ".join(
        f"{attempt.candidate!r} ({attempt.diagnostic})"
        for attempt in capability.attempts
    )
    attempted = "" if not attempts else f"; candidates: {attempts}"
    return f"diagnostic={capability.diagnostic}; {source}{configured}{attempted}"


class TexCapabilities(_StrictModel):
    pdflatex: ToolCapability
    lualatex: ToolCapability
    synctex: ToolCapability


class HostToolCapabilities(_StrictModel):
    protocol_version: HostToolProtocolVersion
    status: Literal["ok"]
    mineru: MineruCapability
    tex: TexCapabilities


class HostToolHealth(_StrictModel):
    protocol_version: HostToolProtocolVersion
    status: Literal["ok"]


class MineruJobRequest(_StrictModel):
    protocol_version: HostToolProtocolVersion = HOST_TOOL_PROTOCOL_VERSION
    job_id: HostToolJobId
    method: Literal["auto"] = "auto"
    backend: Literal["hybrid-engine"] = "hybrid-engine"
    effort: Literal["medium"] = "medium"
    timeout_seconds: float = Field(gt=0.0, le=MAX_MINERU_TIMEOUT_SECONDS)


class TexQuery(_StrictModel):
    object_id: str
    source_member: str
    recorder_spelling: str
    line: int = Field(ge=1, le=MAX_TEX_QUERY_LINE)

    @field_validator("object_id")
    @classmethod
    def _validate_object_id(cls, value: str) -> str:
        if _OBJECT_ID_RE.fullmatch(value) is None:
            raise ValueError("object ID is not an admitted bounded token")
        return value

    @field_validator("source_member")
    @classmethod
    def _validate_source_member(cls, value: str) -> str:
        return validate_source_member(value)

    @field_validator("recorder_spelling")
    @classmethod
    def _validate_recorder_spelling(cls, value: str) -> str:
        try:
            return validate_recorder_spelling(value)
        except WireError as exc:
            raise ValueError("recorder spelling is not an admitted TeX path") from exc


class TexJobRequest(_StrictModel):
    protocol_version: HostToolProtocolVersion = HOST_TOOL_PROTOCOL_VERSION
    job_id: HostToolJobId
    phase: Literal["aux", "synctex_compile", "synctex_query"]
    engine: Literal["pdflatex", "lualatex"]
    target_member: str
    timeout_seconds: float = Field(gt=0.0, le=MAX_TEX_TIMEOUT_SECONDS)
    queries: tuple[TexQuery, ...] = Field(default=(), max_length=MAX_TEX_QUERIES)
    artifact_job_id: HostToolJobId | None = None
    artifact_id: HostToolJobId | None = None

    @field_validator("target_member")
    @classmethod
    def _validate_target_member(cls, value: str) -> str:
        value = validate_source_member(value)
        if not value.lower().endswith(".tex"):
            raise ValueError("TeX target must name a .tex source member")
        return value

    def model_post_init(self, __context: object) -> None:
        if self.phase == "synctex_query":
            if (
                not self.queries
                or self.artifact_job_id is None
                or self.artifact_id is None
            ):
                raise ValueError(
                    "SyncTeX query jobs require bound artifacts and queries"
                )
        elif (
            self.queries
            or self.artifact_job_id is not None
            or self.artifact_id is not None
        ):
            raise ValueError("compile jobs do not accept SyncTeX query fields")


class TexArtifactReference(_StrictModel):
    kind: Literal["aux", "fls", "pdf", "synctex"]
    source_member: str
    result_member: str

    @field_validator("source_member")
    @classmethod
    def _validate_source_member(cls, value: str) -> str:
        return validate_source_member(value)

    @field_validator("result_member")
    @classmethod
    def _validate_result_member(cls, value: str) -> str:
        value = validate_result_member(value)
        if not value.startswith(f"{_FIXED_TEX_ARTIFACT_ROOT.as_posix()}/"):
            raise ValueError("TeX artifact must use the fixed artifact root")
        return value

    @model_validator(mode="after")
    def _require_kind_suffix(self) -> Self:
        source_member = self.source_member.lower()
        admitted_suffixes = {
            "aux": (".aux",),
            "fls": (".fls",),
            "pdf": (".pdf",),
            "synctex": (".synctex", ".synctex.gz"),
        }[self.kind]
        if not source_member.endswith(admitted_suffixes):
            raise ValueError("TeX artifact kind must match its source-member suffix")
        return self


class TexQueryResultReference(_StrictModel):
    object_id: str
    result_member: str
    return_code: int

    @field_validator("object_id")
    @classmethod
    def _validate_object_id(cls, value: str) -> str:
        if _OBJECT_ID_RE.fullmatch(value) is None:
            raise ValueError("object ID is not an admitted bounded token")
        return value

    @field_validator("result_member")
    @classmethod
    def _validate_result_member(cls, value: str) -> str:
        value = validate_result_member(value)
        if not value.startswith(
            f"{_FIXED_TEX_QUERY_ROOT.as_posix()}/"
        ) or not value.endswith(".txt"):
            raise ValueError("SyncTeX query output must use the fixed query root")
        return value


class TexResultManifest(_StrictModel):
    operation: Literal["tex"]
    status: Literal["succeeded"]
    phase: Literal["aux", "synctex_compile", "synctex_query"]
    target_member: str
    execution_source_root: str = Field(
        min_length=1, max_length=MAX_EXECUTION_SOURCE_ROOT_LENGTH
    )
    artifact_id: HostToolJobId | None = None
    return_code: int
    artifacts: tuple[TexArtifactReference, ...] = Field(max_length=MAX_RESULT_MEMBERS)
    queries: tuple[TexQueryResultReference, ...] = Field(
        default=(),
        max_length=MAX_TEX_QUERIES,
    )

    @field_validator("target_member")
    @classmethod
    def _validate_target_member(cls, value: str) -> str:
        return validate_source_member(value)

    @field_validator("execution_source_root")
    @classmethod
    def _validate_execution_root(cls, value: str) -> str:
        path = PurePosixPath(value)
        if not path.is_absolute() or "\x00" in value or "\\" in value:
            raise ValueError("execution source root must be one absolute POSIX path")
        return value

    @model_validator(mode="after")
    def _require_exact_reference_sets(self) -> Self:
        artifact_keys = [
            (artifact.kind, artifact.source_member) for artifact in self.artifacts
        ]
        artifact_members = [artifact.result_member for artifact in self.artifacts]
        query_ids = [query.object_id for query in self.queries]
        query_members = [query.result_member for query in self.queries]
        if len(set(artifact_keys)) != len(artifact_keys):
            raise ValueError("TeX manifest repeats one typed artifact")
        if len(set(artifact_members + query_members)) != len(
            artifact_members + query_members
        ):
            raise ValueError("TeX manifest repeats one result member")
        if len(set(query_ids)) != len(query_ids):
            raise ValueError("TeX manifest repeats one query ID")
        if self.phase != "synctex_query" and self.queries:
            raise ValueError("AUX result must not contain SyncTeX queries")
        kinds = [artifact.kind for artifact in self.artifacts]
        if self.phase == "aux" and any(kind not in {"aux", "fls"} for kind in kinds):
            raise ValueError("AUX result may contain only AUX and FLS artifacts")
        if self.phase == "synctex_compile" and (
            kinds.count("pdf") != 1 or kinds.count("synctex") != 1
        ):
            raise ValueError("SyncTeX result requires one PDF and one SyncTeX artifact")
        if self.phase == "synctex_compile" and self.artifact_id is None:
            raise ValueError("SyncTeX compile result requires an artifact identity")
        if self.phase == "synctex_query" and (
            self.artifact_id is None or self.artifacts
        ):
            raise ValueError("SyncTeX query result must reference retained artifacts")
        if self.phase == "aux" and self.artifact_id is not None:
            raise ValueError("AUX result does not retain an artifact identity")
        return self


class CancelJobRequest(_StrictModel):
    protocol_version: HostToolProtocolVersion = HOST_TOOL_PROTOCOL_VERSION


class HostToolJobResponse(_StrictModel):
    protocol_version: HostToolProtocolVersion
    job_id: HostToolJobId
    status: Literal[
        "succeeded",
        "failed",
        "timed_out",
        "cancelled",
        "unavailable",
        "rejected",
    ]
    code: DiagnosticCode
    result_member: str | None = None

    @field_validator("result_member")
    @classmethod
    def _validate_fixed_result_member(cls, value: str | None) -> str | None:
        if value is not None and value != _FIXED_MANIFEST.as_posix():
            raise ValueError("job result must use the fixed manifest member")
        return value

    @model_validator(mode="after")
    def _require_result_only_on_success(self) -> Self:
        if (self.status == "succeeded") != (self.result_member is not None):
            raise ValueError("only a successful job may publish one result manifest")
        return self


class CancelJobResponse(_StrictModel):
    protocol_version: HostToolProtocolVersion
    job_id: HostToolJobId
    status: Literal["cancelled", "not_active", "unknown"]
    code: DiagnosticCode
