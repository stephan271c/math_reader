"""Versioned, operation-specific host-tool HTTP models.

HTTP carries only control metadata. Document and compiler artifacts cross the
host/container boundary through the private spool.
"""

from __future__ import annotations

from pathlib import PurePosixPath
import re
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)


HOST_TOOL_PROTOCOL_VERSION = 1
HOST_TOOL_AUTH_HEADER = "Authorization"
HOST_TOOL_CAPABILITIES_PATH = "/v1/capabilities"
HOST_TOOL_HEALTH_PATH = "/v1/health"
HOST_TOOL_MINERU_PATH = "/v1/jobs/mineru"
HOST_TOOL_TEX_PATH = "/v1/jobs/tex"
HOST_TOOL_CANCEL_PATH = "/v1/jobs/{job_id}/cancel"

HostToolJobId = Annotated[
    str,
    StringConstraints(pattern=r"^[0-9a-f]{32}$"),
]
DiagnosticCode = Annotated[
    str,
    StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$"),
]
_OBJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_EXECUTION_ROOT_RE = re.compile(r"^.*/\.work-([0-9a-f]{32})-[A-Za-z0-9_-]+/source$")


def validate_source_member(value: str) -> str:
    """Admit one normalized TeX source-tree member, never a host path."""

    if not value or "\\" in value or "\x00" in value:
        raise ValueError("source member must be a nonblank POSIX relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or path.as_posix() != value:
        raise ValueError("source member must be a normalized relative path")
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("source member contains an unsafe path component")
    if len(value.encode("utf-8")) > 512:
        raise ValueError("source member is too long")
    return value


def validate_result_member(value: str) -> str:
    if not value.startswith("result/"):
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
    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolCapability(_StrictModel):
    available: bool
    version: str | None = Field(default=None, max_length=128)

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


class TexCapabilities(_StrictModel):
    pdflatex: ToolCapability
    lualatex: ToolCapability
    synctex: ToolCapability


class HostToolCapabilities(_StrictModel):
    protocol_version: Literal[1]
    status: Literal["ok"]
    mineru: ToolCapability
    tex: TexCapabilities


class HostToolHealth(_StrictModel):
    protocol_version: Literal[1]
    status: Literal["ok"]


class MineruJobRequest(_StrictModel):
    protocol_version: Literal[1] = HOST_TOOL_PROTOCOL_VERSION
    job_id: HostToolJobId
    method: Literal["auto"] = "auto"
    backend: Literal["hybrid-engine"] = "hybrid-engine"
    effort: Literal["medium"] = "medium"
    timeout_seconds: float = Field(gt=0.0, le=21_600.0)


class TexQuery(_StrictModel):
    object_id: str
    source_member: str
    recorder_spelling: str
    line: int = Field(ge=1, le=10_000_000)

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
        if (
            not value
            or "\x00" in value
            or "\\" in value
            or ":" in value
            or len(value.encode("utf-8")) > 1024
            or any(ord(character) < 32 for character in value)
        ):
            raise ValueError("recorder spelling is not an admitted TeX path")
        return value


class TexJobRequest(_StrictModel):
    protocol_version: Literal[1] = HOST_TOOL_PROTOCOL_VERSION
    job_id: HostToolJobId
    phase: Literal["aux", "synctex_compile", "synctex_query"]
    engine: Literal["pdflatex", "lualatex"]
    target_member: str
    timeout_seconds: float = Field(gt=0.0, le=300.0)
    queries: tuple[TexQuery, ...] = Field(default=(), max_length=512)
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
        if not value.startswith("result/artifacts/"):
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
        if not value.startswith("result/queries/") or not value.endswith(".txt"):
            raise ValueError("SyncTeX query output must use the fixed query root")
        return value


class TexResultManifest(_StrictModel):
    operation: Literal["tex"]
    status: Literal["succeeded"]
    phase: Literal["aux", "synctex_compile", "synctex_query"]
    target_member: str
    execution_source_root: str = Field(min_length=1, max_length=4096)
    artifact_id: HostToolJobId | None = None
    return_code: int
    artifacts: tuple[TexArtifactReference, ...] = Field(max_length=4096)
    queries: tuple[TexQueryResultReference, ...] = Field(
        default=(),
        max_length=512,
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
    protocol_version: Literal[1] = HOST_TOOL_PROTOCOL_VERSION


class HostToolJobResponse(_StrictModel):
    protocol_version: Literal[1]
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
    result_member: Literal["result/manifest.json"] | None = None

    @model_validator(mode="after")
    def _require_result_only_on_success(self) -> Self:
        if (self.status == "succeeded") != (self.result_member is not None):
            raise ValueError("only a successful job may publish one result manifest")
        return self


class CancelJobResponse(_StrictModel):
    protocol_version: Literal[1]
    job_id: HostToolJobId
    status: Literal["cancelled", "not_active", "unknown"]
    code: DiagnosticCode
