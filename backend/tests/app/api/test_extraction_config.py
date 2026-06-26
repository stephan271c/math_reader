from __future__ import annotations

import pytest
from fastapi.exceptions import RequestValidationError

from app.api.extraction_config import (
    resolve_request_extraction_config,
    resolve_upload_extraction_config,
)
from app.core.config import Settings
from app.ingestion.schemas import ExtractionPipelineConfig


UPLOAD_DEFAULTS = {
    "api_key": None,
    "model": None,
    "provider": None,
    "base_url": None,
    "chunk_limit": None,
    "reasoning_effort": None,
}


def _issue_paths(exc: RequestValidationError) -> list[list[object]]:
    return [list(error["loc"]) for error in exc.errors()]


def _upload_kwargs(**overrides) -> dict:
    return {**UPLOAD_DEFAULTS, **overrides, "settings": Settings(_env_file=None)}


@pytest.mark.parametrize(
    ("resolver", "kwargs", "expected_paths"),
    [
        pytest.param(
            "upload",
            {
                "api_key": "request-key",
                "model": "request-model",
                "provider": "auto",
                "base_url": "https://request.test/v1",
            },
            [["body", "extraction_provider"]],
            id="upload-provider-alias",
        ),
        pytest.param(
            "upload",
            {"reasoning_effort": "extreme"},
            [["body", "extraction_reasoning_effort"]],
            id="upload-reasoning-effort-alias",
        ),
        pytest.param(
            "upload",
            {"api_key": "request-key"},
            [["body", "extraction_model"], ["body", "extraction_base_url"]],
            id="upload-missing-identity-aliases",
        ),
        pytest.param(
            "request",
            {"config": ExtractionPipelineConfig(api_key="request-key")},
            [["body", "model"], ["body", "base_url"]],
            id="request-missing-identity-prefix",
        ),
        pytest.param(
            "upload",
            {"chunk_limit": 12_000},
            [
                ["body", "extraction_api_key"],
                ["body", "extraction_model"],
                ["body", "extraction_base_url"],
            ],
            id="upload-partial-override-aliases",
        ),
    ],
)
def test_extraction_config_validation_paths_are_rewritten_for_request_body(
    resolver: str,
    kwargs: dict,
    expected_paths: list[list[object]],
) -> None:
    with pytest.raises(RequestValidationError) as exc_info:
        if resolver == "upload":
            resolve_upload_extraction_config(**_upload_kwargs(**kwargs))
        else:
            resolve_request_extraction_config(
                kwargs["config"],
                settings=Settings(_env_file=None),
            )

    assert _issue_paths(exc_info.value) == expected_paths
