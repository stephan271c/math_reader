"""Dependency-free authority for the optional host-tool wire contract."""

from __future__ import annotations

import json
import math
from pathlib import PurePosixPath
import re


PROTOCOL_VERSION = 1
AUTH_HEADER = "Authorization"
HEALTH_PATH = "/v1/health"
CAPABILITIES_PATH = "/v1/capabilities"
MINERU_PATH = "/v1/jobs/mineru"
TEX_PATH = "/v1/jobs/tex"
CANCEL_PATH = "/v1/jobs/{job_id}/cancel"
CANCEL_PATH_RE = re.compile(r"^/v1/jobs/([0-9a-f]{32})/cancel$")
MAX_HTTP_BYTES = 64 * 1024
MAX_MINERU_PDF_BYTES = 50 * 1024 * 1024
MAX_TEX_MEMBER_BYTES = 25 * 1024 * 1024
MAX_TEX_TOTAL_BYTES = 100 * 1024 * 1024
MAX_TEX_MEMBERS = 4096
MAX_MINERU_MARKDOWN_BYTES = 32 * 1024 * 1024
MAX_MINERU_CONTENT_LIST_BYTES = 64 * 1024 * 1024
MAX_RESULT_BYTES = 128 * 1024 * 1024
MAX_RESULT_MEMBERS = 4096
MAX_TEX_AUX_BYTES = 8 * 1024 * 1024
MAX_TEX_FLS_BYTES = 8 * 1024 * 1024
MAX_TEX_PDF_BYTES = 64 * 1024 * 1024
MAX_TEX_SYNCTEX_BYTES = 16 * 1024 * 1024
MAX_SYNCTEX_QUERY_OUTPUT_BYTES = 256 * 1024
MAX_VERSION_OUTPUT_BYTES = 4096
STALE_JOB_SECONDS = 24 * 60 * 60
JOB_ID_LENGTH = 32
FIXED_MINERU_INPUT = PurePosixPath("input/source.pdf")
FIXED_MANIFEST = PurePosixPath("result/manifest.json")
FIXED_MINERU_MARKDOWN = PurePosixPath("result/source.md")
FIXED_MINERU_CONTENT_LIST = PurePosixPath("result/source_content_list_v2.json")
JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
OBJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
STAGING_JOB_RE = re.compile(r"^\.(?:incoming|result|work)-([0-9a-f]{32})(?:-|$)")


class WireError(ValueError):
    """One content-free wire rejection code."""


def validate_job_id(value: object) -> str:
    if not isinstance(value, str) or JOB_ID_RE.fullmatch(value) is None:
        raise WireError("invalid_job_id")
    return value


def is_job_id(value: str) -> bool:
    return JOB_ID_RE.fullmatch(value) is not None


def validate_source_member(value: object) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise WireError("invalid_member")
    path = PurePosixPath(value)
    if path.is_absolute() or path.as_posix() != value:
        raise WireError("invalid_member")
    if any(part in {"", ".", ".."} for part in path.parts):
        raise WireError("invalid_member")
    if len(value.encode("utf-8")) > 512:
        raise WireError("invalid_member")
    return value


def validate_recorder_spelling(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\x00" in value
        or "\\" in value
        or ":" in value
        or len(value.encode("utf-8")) > 1024
        or any(ord(character) < 32 for character in value)
    ):
        raise WireError("invalid_query")
    return value


def _exact(
    value: object, *, required: set[str], optional: set[str] = frozenset()
) -> dict[str, object]:
    if (
        not isinstance(value, dict)
        or set(value) - required - optional
        or not required.issubset(value)
    ):
        raise WireError("invalid_request")
    return value


require_exact_object = _exact


def version_from_output(output: bytes) -> str | None:
    text = output.decode("utf-8", errors="replace").replace("\r", "\n")
    match = re.search(
        r"(?<![A-Za-z0-9])v?(\d+\.\d+(?:\.\d+)?(?:[-+._]?[A-Za-z0-9]+)*)",
        text,
        re.IGNORECASE,
    )
    return match.group(1)[:128] if match is not None else None


def _protocol(value: object) -> None:
    if type(value) is not int or value != PROTOCOL_VERSION:
        raise WireError("incompatible_protocol")


def _timeout(value: object, maximum: float) -> float:
    if type(value) not in {int, float}:
        raise WireError("invalid_timeout")
    selected = float(value)
    if not math.isfinite(selected) or not 0 < selected <= maximum:
        raise WireError("invalid_timeout")
    return selected


def decode_mineru_request(value: object) -> dict[str, object]:
    request = _exact(
        value,
        required={
            "protocol_version",
            "job_id",
            "method",
            "backend",
            "effort",
            "timeout_seconds",
        },
    )
    _protocol(request["protocol_version"])
    request["job_id"] = validate_job_id(request["job_id"])
    if request["method"] != "auto":
        raise WireError("invalid_method")
    if request["backend"] != "hybrid-engine":
        raise WireError("invalid_backend")
    if request["effort"] != "medium":
        raise WireError("invalid_effort")
    request["timeout_seconds"] = _timeout(request["timeout_seconds"], 21_600.0)
    return request


def decode_tex_request(value: object) -> dict[str, object]:
    request = _exact(
        value,
        required={
            "protocol_version",
            "job_id",
            "phase",
            "engine",
            "target_member",
            "timeout_seconds",
            "queries",
            "artifact_job_id",
            "artifact_id",
        },
    )
    _protocol(request["protocol_version"])
    request["job_id"] = validate_job_id(request["job_id"])
    if request["phase"] not in {"aux", "synctex_compile", "synctex_query"}:
        raise WireError("invalid_phase")
    if request["engine"] not in {"pdflatex", "lualatex"}:
        raise WireError("invalid_engine")
    target = validate_source_member(request["target_member"])
    if not target.lower().endswith(".tex"):
        raise WireError("invalid_tex_target")
    request["target_member"] = target
    request["timeout_seconds"] = _timeout(request["timeout_seconds"], 300.0)
    raw_queries = request["queries"]
    if not isinstance(raw_queries, list) or len(raw_queries) > 512:
        raise WireError("invalid_queries")
    queries: list[dict[str, object]] = []
    for raw in raw_queries:
        query = _exact(
            raw,
            required={"object_id", "source_member", "recorder_spelling", "line"},
        )
        if (
            not isinstance(query["object_id"], str)
            or OBJECT_ID_RE.fullmatch(query["object_id"]) is None
        ):
            raise WireError("invalid_query")
        line = query["line"]
        if type(line) is not int or not 1 <= line <= 10_000_000:
            raise WireError("invalid_query")
        queries.append(
            {
                "object_id": query["object_id"],
                "source_member": validate_source_member(query["source_member"]),
                "recorder_spelling": validate_recorder_spelling(
                    query["recorder_spelling"]
                ),
                "line": line,
            }
        )
    if request["phase"] == "synctex_query":
        request["artifact_job_id"] = validate_job_id(request["artifact_job_id"])
        request["artifact_id"] = validate_job_id(request["artifact_id"])
        if not queries:
            raise WireError("invalid_queries")
    elif (
        queries
        or request["artifact_job_id"] is not None
        or request["artifact_id"] is not None
    ):
        raise WireError("invalid_queries")
    request["queries"] = queries
    return request


def decode_cancel_request(value: object) -> None:
    request = _exact(value, required={"protocol_version"})
    _protocol(request["protocol_version"])


def loads_strict(payload: bytes) -> object:
    def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        value: dict[str, object] = {}
        for key, item in items:
            if key in value:
                raise WireError("duplicate_json_member")
            value[key] = item
        return value

    try:
        return json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=pairs,
            parse_constant=lambda _value: (_ for _ in ()).throw(
                WireError("malformed_json")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise WireError("malformed_json") from exc
