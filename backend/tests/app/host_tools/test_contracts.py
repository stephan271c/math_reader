from __future__ import annotations

import json
import pytest
from pydantic import ValidationError
import host_tool_wire

from app.host_tools.contracts import (
    HOST_TOOL_CANCEL_PATH,
    HOST_TOOL_PROTOCOL_VERSION,
    HostToolJobResponse,
    TexArtifactReference,
    TexJobRequest,
    TexQuery,
    ToolCapability,
)


JOB_ID = "a" * 32


def test_pydantic_adapter_uses_the_dependency_free_wire_authority() -> None:
    assert HOST_TOOL_PROTOCOL_VERSION == host_tool_wire.PROTOCOL_VERSION
    assert HOST_TOOL_CANCEL_PATH == host_tool_wire.CANCEL_PATH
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
    assert TexJobRequest.model_validate_json(json.dumps(valid)).model_dump(
        mode="json"
    ) == valid
    assert host_tool_wire.decode_tex_request(dict(valid)) == valid
    for invalid_timeout in (True, "1"):
        invalid = {**valid, "timeout_seconds": invalid_timeout}
        with pytest.raises(ValidationError):
            TexJobRequest.model_validate_json(json.dumps(invalid))
        with pytest.raises(host_tool_wire.WireError):
            host_tool_wire.decode_tex_request(invalid)


def test_capability_requires_version_only_when_available() -> None:
    assert ToolCapability(available=True, version="3.4.0").version == "3.4.0"
    assert ToolCapability(available=False).version is None

    with pytest.raises(ValidationError):
        ToolCapability(available=True)
    with pytest.raises(ValidationError):
        ToolCapability(available=False, version="3.4.0")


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
