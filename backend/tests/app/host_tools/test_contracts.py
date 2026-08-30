from __future__ import annotations

import json
import pytest
from pydantic import ValidationError
import host_tool_wire
from app.host_tools import contracts as contracts_module
from app.host_tools import spool as spool_module

from app.host_tools.contracts import (
    HOST_TOOL_CANCEL_PATH,
    HOST_TOOL_PROTOCOL_VERSION,
    HostToolJobResponse,
    MineruCapability,
    MineruJobRequest,
    TexArtifactReference,
    TexJobRequest,
    TexQuery,
    ToolCapability,
)


JOB_ID = "a" * 32


def test_pydantic_adapter_uses_the_dependency_free_wire_authority() -> None:
    shared_contract_facts = (
        ("HOST_TOOL_PROTOCOL_VERSION", "PROTOCOL_VERSION"),
        ("HOST_TOOL_AUTH_HEADER", "AUTH_HEADER"),
        ("HOST_TOOL_HEALTH_PATH", "HEALTH_PATH"),
        ("HOST_TOOL_CAPABILITIES_PATH", "CAPABILITIES_PATH"),
        ("HOST_TOOL_MINERU_PATH", "MINERU_PATH"),
        ("HOST_TOOL_TEX_PATH", "TEX_PATH"),
        ("HOST_TOOL_CANCEL_PATH", "CANCEL_PATH"),
    )
    for adapter_name, wire_name in shared_contract_facts:
        assert getattr(contracts_module, adapter_name) == getattr(
            host_tool_wire, wire_name
        )
    shared_spool_facts = (
        ("_FIXED_OPERATION", "FIXED_OPERATION"),
        ("_FIXED_MINERU_INPUT", "FIXED_MINERU_INPUT"),
        ("_FIXED_TEX_INPUT_ROOT", "FIXED_TEX_INPUT_ROOT"),
        ("_FIXED_RESULT_ROOT", "FIXED_RESULT_ROOT"),
        ("_FIXED_MANIFEST", "FIXED_MANIFEST"),
        ("_FIXED_TEX_ARTIFACT_ROOT", "FIXED_TEX_ARTIFACT_ROOT"),
        ("_FIXED_SYNCTEX_QUERIES", "FIXED_SYNCTEX_QUERIES"),
        ("_FIXED_MINERU_MARKDOWN", "FIXED_MINERU_MARKDOWN"),
        ("_FIXED_MINERU_CONTENT_LIST", "FIXED_MINERU_CONTENT_LIST"),
    )
    for adapter_name, wire_name in shared_spool_facts:
        assert getattr(spool_module, adapter_name) == getattr(host_tool_wire, wire_name)
    assert contracts_module._JOB_ID_RE is host_tool_wire.JOB_ID_RE
    assert HOST_TOOL_PROTOCOL_VERSION == host_tool_wire.PROTOCOL_VERSION
    assert HOST_TOOL_CANCEL_PATH == host_tool_wire.CANCEL_PATH
    assert spool_module.MAX_RESULT_TOTAL_BYTES == host_tool_wire.MAX_RESULT_BYTES
    assert spool_module.MAX_RESULT_MEMBERS == host_tool_wire.MAX_RESULT_MEMBERS
    assert (
        spool_module.MAX_TEX_SOURCE_MEMBER_BYTES == host_tool_wire.MAX_TEX_MEMBER_BYTES
    )
    assert spool_module.MAX_TEX_SOURCE_MEMBERS == host_tool_wire.MAX_TEX_MEMBERS
    assert spool_module.MAX_TEX_SOURCE_TOTAL_BYTES == host_tool_wire.MAX_TEX_TOTAL_BYTES
    valid = {
        "protocol_version": 1,
        "job_id": JOB_ID,
        "phase": "aux",
        "engine": "pdflatex",
        "target_member": "main.tex",
        "timeout_seconds": 1.0,
        "queries": [],
        "artifact_job_id": None,
        "artifact_id": None,
    }
    assert (
        TexJobRequest.model_validate_json(json.dumps(valid)).model_dump(mode="json")
        == valid
    )
    assert host_tool_wire.decode_tex_request(dict(valid)) == valid
    for invalid_timeout in (True, "1"):
        invalid = {**valid, "timeout_seconds": invalid_timeout}
        with pytest.raises(ValidationError):
            TexJobRequest.model_validate_json(json.dumps(invalid))
        with pytest.raises(host_tool_wire.WireError):
            host_tool_wire.decode_tex_request(invalid)


@pytest.mark.parametrize(
    ("protocol_version", "accepted"),
    [
        (host_tool_wire.PROTOCOL_VERSION, True),
        (host_tool_wire.PROTOCOL_VERSION + 1, False),
        (True, False),
        ("1", False),
    ],
)
def test_protocol_version_boundary_matches_primitive_decoder(
    protocol_version: object, accepted: bool
) -> None:
    request = {
        "protocol_version": protocol_version,
        "job_id": JOB_ID,
        "method": "auto",
        "backend": "hybrid-engine",
        "effort": "medium",
        "timeout_seconds": 1.0,
    }

    pydantic_accepted = True
    primitive_accepted = True
    try:
        MineruJobRequest.model_validate(request)
    except ValidationError:
        pydantic_accepted = False
    try:
        host_tool_wire.decode_mineru_request(dict(request))
    except host_tool_wire.WireError:
        primitive_accepted = False

    assert pydantic_accepted is primitive_accepted is accepted


@pytest.mark.parametrize(
    ("value", "accepted"),
    [
        (0.0, False),
        (host_tool_wire.MAX_MINERU_TIMEOUT_SECONDS, True),
        (host_tool_wire.MAX_MINERU_TIMEOUT_SECONDS + 0.1, False),
        (True, False),
        ("1", False),
    ],
)
def test_mineru_timeout_boundaries_match_primitive_decoder(
    value: object, accepted: bool
) -> None:
    request = {
        "protocol_version": host_tool_wire.PROTOCOL_VERSION,
        "job_id": JOB_ID,
        "method": "auto",
        "backend": "hybrid-engine",
        "effort": "medium",
        "timeout_seconds": value,
    }

    pydantic_accepted = True
    primitive_accepted = True
    try:
        MineruJobRequest.model_validate(request)
    except ValidationError:
        pydantic_accepted = False
    try:
        host_tool_wire.decode_mineru_request(dict(request))
    except host_tool_wire.WireError:
        primitive_accepted = False

    assert pydantic_accepted is primitive_accepted is accepted


def _query_request(**query_updates: object) -> dict[str, object]:
    query = {
        "object_id": "statement-1",
        "source_member": "main.tex",
        "recorder_spelling": "main.tex",
        "line": 1,
        **query_updates,
    }
    return {
        "protocol_version": host_tool_wire.PROTOCOL_VERSION,
        "job_id": JOB_ID,
        "phase": "synctex_query",
        "engine": "pdflatex",
        "target_member": "main.tex",
        "timeout_seconds": host_tool_wire.MAX_TEX_TIMEOUT_SECONDS,
        "queries": [query],
        "artifact_job_id": "b" * host_tool_wire.JOB_ID_LENGTH,
        "artifact_id": "c" * host_tool_wire.JOB_ID_LENGTH,
    }


@pytest.mark.parametrize(
    ("value", "accepted"),
    [
        (0.0, False),
        (host_tool_wire.MAX_TEX_TIMEOUT_SECONDS, True),
        (host_tool_wire.MAX_TEX_TIMEOUT_SECONDS + 0.1, False),
        (True, False),
        ("1", False),
    ],
)
def test_tex_timeout_boundaries_match_primitive_decoder(
    value: object, accepted: bool
) -> None:
    request = _query_request()
    request["timeout_seconds"] = value

    pydantic_accepted = True
    primitive_accepted = True
    try:
        TexJobRequest.model_validate_json(json.dumps(request))
    except ValidationError:
        pydantic_accepted = False
    try:
        host_tool_wire.decode_tex_request(dict(request))
    except host_tool_wire.WireError:
        primitive_accepted = False

    assert pydantic_accepted is primitive_accepted is accepted


@pytest.mark.parametrize(
    ("field", "value", "accepted"),
    [
        ("line", 1, True),
        ("line", host_tool_wire.MAX_TEX_QUERY_LINE, True),
        ("line", 0, False),
        ("line", host_tool_wire.MAX_TEX_QUERY_LINE + 1, False),
        ("object_id", "a" * host_tool_wire.MAX_OBJECT_ID_LENGTH, True),
        ("object_id", "a" * (host_tool_wire.MAX_OBJECT_ID_LENGTH + 1), False),
        (
            "recorder_spelling",
            "a" * host_tool_wire.MAX_RECORDER_SPELLING_BYTES,
            True,
        ),
        (
            "recorder_spelling",
            "a" * (host_tool_wire.MAX_RECORDER_SPELLING_BYTES + 1),
            False,
        ),
    ],
)
def test_tex_query_scalar_boundaries_match_primitive_decoder(
    field: str, value: object, accepted: bool
) -> None:
    request = _query_request(**{field: value})

    pydantic_accepted = True
    primitive_accepted = True
    try:
        TexJobRequest.model_validate_json(json.dumps(request))
    except ValidationError:
        pydantic_accepted = False
    try:
        host_tool_wire.decode_tex_request(dict(request))
    except host_tool_wire.WireError:
        primitive_accepted = False

    assert pydantic_accepted is primitive_accepted is accepted


@pytest.mark.parametrize(
    "query_count", [host_tool_wire.MAX_TEX_QUERIES, host_tool_wire.MAX_TEX_QUERIES + 1]
)
def test_tex_query_count_boundary_matches_primitive_decoder(query_count: int) -> None:
    request = _query_request()
    request["queries"] = request["queries"] * query_count
    expected = query_count == host_tool_wire.MAX_TEX_QUERIES

    pydantic_accepted = True
    primitive_accepted = True
    try:
        TexJobRequest.model_validate_json(json.dumps(request))
    except ValidationError:
        pydantic_accepted = False
    try:
        host_tool_wire.decode_tex_request(dict(request))
    except host_tool_wire.WireError:
        primitive_accepted = False

    assert pydantic_accepted is primitive_accepted is expected


@pytest.mark.parametrize(
    ("job_id", "target_member", "accepted"),
    [
        ("a" * host_tool_wire.JOB_ID_LENGTH, "a" * 508 + ".tex", True),
        ("a" * (host_tool_wire.JOB_ID_LENGTH - 1), "main.tex", False),
        ("g" * host_tool_wire.JOB_ID_LENGTH, "main.tex", False),
        (
            "a" * host_tool_wire.JOB_ID_LENGTH,
            "a" * 509 + ".tex",
            False,
        ),
    ],
)
def test_job_and_source_member_boundaries_match_primitive_decoder(
    job_id: str, target_member: str, accepted: bool
) -> None:
    request = {
        "protocol_version": host_tool_wire.PROTOCOL_VERSION,
        "job_id": job_id,
        "phase": "aux",
        "engine": "pdflatex",
        "target_member": target_member,
        "timeout_seconds": host_tool_wire.MAX_TEX_TIMEOUT_SECONDS,
        "queries": [],
        "artifact_job_id": None,
        "artifact_id": None,
    }

    pydantic_accepted = True
    primitive_accepted = True
    try:
        TexJobRequest.model_validate_json(json.dumps(request))
    except ValidationError:
        pydantic_accepted = False
    try:
        host_tool_wire.decode_tex_request(dict(request))
    except host_tool_wire.WireError:
        primitive_accepted = False

    assert pydantic_accepted is primitive_accepted is accepted


def test_capability_requires_version_only_when_available() -> None:
    assert ToolCapability(available=True, version="3.4.0").version == "3.4.0"
    assert ToolCapability(available=False).version is None

    with pytest.raises(ValidationError):
        ToolCapability(available=True)
    with pytest.raises(ValidationError):
        ToolCapability(available=False, version="3.4.0")


def test_mineru_capability_requires_detailed_resolution_state() -> None:
    with pytest.raises(ValidationError):
        MineruCapability(available=False, version=None)

    capability = MineruCapability(
        available=True,
        version="3.4.0",
        configured_path="/opt/mineru-project",
        executable="/opt/mineru-project/.venv/bin/mineru",
        discovery_source="configured",
        attempts=(
            {
                "candidate": "/opt/mineru-project/.venv/bin/mineru",
                "diagnostic": "available",
            },
        ),
        diagnostic=None,
    )

    assert capability.executable == "/opt/mineru-project/.venv/bin/mineru"

    exhausted = MineruCapability(
        available=False,
        version=None,
        configured_path="/opt/mineru-project",
        executable=None,
        discovery_source="configured",
        attempts=(
            {
                "candidate": "/opt/mineru-project/.venv/bin/mineru",
                "diagnostic": "probe_timed_out",
            },
        ),
        diagnostic="probe_budget_exhausted",
    )

    assert exhausted.diagnostic == "probe_budget_exhausted"


@pytest.mark.parametrize(
    ("source", "configured_path", "diagnostic", "accepted"),
    [
        ("path", None, "path_not_found", True),
        ("path", None, "probe_budget_exhausted", True),
        ("path", None, "configured_path_missing", False),
        ("path", None, "no_supported_candidate", False),
        ("configured", "/opt/mineru", "configured_path_missing", True),
        ("configured", "/opt/mineru", "configured_path_unsupported", True),
        ("configured", "/opt/mineru", "probe_budget_exhausted", True),
        ("configured", "/opt/mineru", "path_not_found", False),
        ("configured", "/opt/mineru", "no_supported_candidate", False),
    ],
)
def test_backend_no_attempt_mineru_diagnostics_match_discovery_source(
    source: str,
    configured_path: str | None,
    diagnostic: str,
    accepted: bool,
) -> None:
    payload = {
        "available": False,
        "version": None,
        "configured_path": configured_path,
        "executable": None,
        "discovery_source": source,
        "attempts": (),
        "diagnostic": diagnostic,
    }

    if accepted:
        assert MineruCapability(**payload).diagnostic == diagnostic
    else:
        with pytest.raises(ValidationError, match="discovery source"):
            MineruCapability(**payload)


@pytest.mark.parametrize(
    "mutation",
    [
        {"available": False, "executable": "/opt/mineru/bin/mineru"},
        {"discovery_source": "path", "configured_path": "/opt/mineru"},
        {"diagnostic": "probe_failed"},
        {"attempts": ({"candidate": "/opt/mineru/other", "diagnostic": "available"},)},
        {
            "attempts": (
                {"candidate": "/opt/mineru/first", "diagnostic": "available"},
                {
                    "candidate": "/opt/mineru/bin/mineru",
                    "diagnostic": "available",
                },
            )
        },
    ],
)
def test_available_mineru_capability_rejects_incoherent_wire_states(
    mutation: dict[str, object],
) -> None:
    payload: dict[str, object] = {
        "available": True,
        "version": "3.4.0",
        "configured_path": "/opt/mineru",
        "executable": "/opt/mineru/bin/mineru",
        "discovery_source": "configured",
        "attempts": (
            {"candidate": "/opt/mineru/bin/mineru", "diagnostic": "available"},
        ),
        "diagnostic": None,
    }
    payload.update(mutation)

    with pytest.raises(ValidationError):
        MineruCapability.model_validate(payload)


@pytest.mark.parametrize(
    ("attempts", "diagnostic"),
    [
        (
            ({"candidate": "/opt/mineru/bin/mineru", "diagnostic": "available"},),
            "probe_failed",
        ),
        (
            ({"candidate": "/opt/mineru/bin/mineru", "diagnostic": "probe_failed"},),
            "version_unrecognized",
        ),
    ],
)
def test_unavailable_mineru_capability_rejects_attempt_disagreement(
    attempts: tuple[dict[str, str], ...], diagnostic: str
) -> None:
    with pytest.raises(ValidationError):
        MineruCapability(
            available=False,
            version=None,
            configured_path="/opt/mineru",
            executable=None,
            discovery_source="configured",
            attempts=attempts,
            diagnostic=diagnostic,
        )


@pytest.mark.parametrize(
    "target",
    ["/tmp/main.tex", "../main.tex", "source/../main.tex", r"source\main.tex"],
)
def test_tex_request_rejects_host_and_traversal_paths(target: str) -> None:
    with pytest.raises(ValidationError):
        TexJobRequest(
            job_id=JOB_ID,
            phase="aux",
            engine="pdflatex",
            target_member=target,
            timeout_seconds=10,
        )


def test_tex_phases_have_operation_specific_query_shape() -> None:
    query = TexQuery(
        object_id="statement:1",
        source_member="main.tex",
        recorder_spelling="./main.tex",
        line=7,
    )

    with pytest.raises(ValidationError):
        TexJobRequest(
            job_id=JOB_ID,
            phase="aux",
            engine="pdflatex",
            target_member="main.tex",
            timeout_seconds=10,
            queries=(query,),
        )

    request = TexJobRequest(
        job_id=JOB_ID,
        phase="synctex_query",
        engine="lualatex",
        target_member="main.tex",
        timeout_seconds=10,
        queries=(query,),
        artifact_job_id="b" * 32,
        artifact_id="c" * 32,
    )
    assert request.queries == (query,)


def test_job_response_requires_exact_success_manifest_invariant() -> None:
    succeeded = HostToolJobResponse(
        protocol_version=1,
        job_id=JOB_ID,
        status="succeeded",
        code="job_succeeded",
        result_member="result/manifest.json",
    )
    assert succeeded.result_member == "result/manifest.json"

    with pytest.raises(ValidationError):
        HostToolJobResponse(
            protocol_version=1,
            job_id=JOB_ID,
            status="succeeded",
            code="job_succeeded",
        )
    with pytest.raises(ValidationError):
        HostToolJobResponse(
            protocol_version=1,
            job_id=JOB_ID,
            status="failed",
            code="job_failed",
            result_member="result/manifest.json",
        )


def test_protocol_models_reject_unknown_remote_execution_fields() -> None:
    with pytest.raises(ValidationError):
        TexJobRequest.model_validate(
            {
                "protocol_version": 1,
                "job_id": JOB_ID,
                "phase": "aux",
                "engine": "pdflatex",
                "target_member": "main.tex",
                "timeout_seconds": 10,
                "argv": ["sh", "-c", "id"],
            }
        )


@pytest.mark.parametrize(
    ("kind", "source_member"),
    [
        ("aux", "main.tex"),
        ("fls", "main.aux"),
        ("pdf", "main.synctex"),
        ("synctex", "main.pdf"),
    ],
)
def test_tex_artifact_kind_requires_matching_source_suffix(
    kind: str,
    source_member: str,
) -> None:
    with pytest.raises(ValidationError):
        TexArtifactReference(
            kind=kind,
            source_member=source_member,
            result_member=f"result/artifacts/{source_member}",
        )

    assert (
        TexArtifactReference(
            kind="synctex",
            source_member="main.synctex.gz",
            result_member="result/artifacts/main.synctex.gz",
        ).kind
        == "synctex"
    )
