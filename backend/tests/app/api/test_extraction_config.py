from __future__ import annotations

import pytest
from fastapi.exceptions import RequestValidationError

from app.api.extraction_config import (
    resolve_request_extraction_config,
    resolve_upload_extraction_config,
)
from app.core.config import Settings
from app.ingestion.schemas import ExtractionPipelineConfig


def _issue_paths(exc: RequestValidationError) -> list[list[object]]:
    return [list(error["loc"]) for error in exc.errors()]


def test_upload_extraction_config_aliases_invalid_provider_path() -> None:
    with pytest.raises(RequestValidationError) as exc_info:
        resolve_upload_extraction_config(
            api_key="request-key",
            model="request-model",
            provider="auto",
            base_url="https://request.test/v1",
            chunk_limit=None,
            reasoning_effort=None,
            settings=Settings(_env_file=None),
        )

    assert _issue_paths(exc_info.value) == [["body", "extraction_provider"]]


def test_upload_extraction_config_aliases_invalid_reasoning_effort_path() -> None:
    with pytest.raises(RequestValidationError) as exc_info:
        resolve_upload_extraction_config(
            api_key=None,
            model=None,
            provider=None,
            base_url=None,
            chunk_limit=None,
            reasoning_effort="extreme",
            settings=Settings(_env_file=None),
        )

    assert _issue_paths(exc_info.value) == [["body", "extraction_reasoning_effort"]]


def test_upload_extraction_config_aliases_missing_request_identity_paths() -> None:
    with pytest.raises(RequestValidationError) as exc_info:
        resolve_upload_extraction_config(
            api_key="request-key",
            model=None,
            provider=None,
            base_url=None,
            chunk_limit=None,
            reasoning_effort=None,
            settings=Settings(_env_file=None),
        )

    assert _issue_paths(exc_info.value) == [
        ["body", "extraction_model"],
        ["body", "extraction_base_url"],
    ]


def test_request_extraction_config_prefixes_missing_identity_paths() -> None:
    with pytest.raises(RequestValidationError) as exc_info:
        resolve_request_extraction_config(
            ExtractionPipelineConfig(api_key="request-key"),
            settings=Settings(_env_file=None),
        )

    assert _issue_paths(exc_info.value) == [
        ["body", "model"],
        ["body", "base_url"],
    ]


def test_upload_extraction_config_aliases_partial_override_without_env() -> None:
    with pytest.raises(RequestValidationError) as exc_info:
        resolve_upload_extraction_config(
            api_key=None,
            model=None,
            provider=None,
            base_url=None,
            chunk_limit=12_000,
            reasoning_effort=None,
            settings=Settings(_env_file=None),
        )

    assert _issue_paths(exc_info.value) == [
        ["body", "extraction_api_key"],
        ["body", "extraction_model"],
        ["body", "extraction_base_url"],
    ]
