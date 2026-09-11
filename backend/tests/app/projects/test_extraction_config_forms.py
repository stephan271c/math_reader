from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.projects.extraction_config_forms import extraction_config_from_upload_form


def test_upload_without_chunk_limit_uses_backend_defaults() -> None:
    assert extraction_config_from_upload_form(chunk_limit=None) is None


@pytest.mark.parametrize("chunk_limit", [1, 10000])
def test_upload_form_preserves_browser_owned_chunk_limit(chunk_limit: int) -> None:
    config = extraction_config_from_upload_form(chunk_limit=chunk_limit)

    assert config is not None
    assert config.model_dump() == {"chunk_limit": chunk_limit, "concurrency": None}


def test_upload_form_accepts_concurrency_without_chunk_override() -> None:
    config = extraction_config_from_upload_form(chunk_limit=None, concurrency=4)
    assert config is not None
    assert config.model_dump() == {"chunk_limit": None, "concurrency": 4}


@pytest.mark.parametrize("concurrency", [0, -1, 1.5])
def test_upload_form_rejects_invalid_concurrency(concurrency) -> None:
    with pytest.raises(ValidationError):
        extraction_config_from_upload_form(chunk_limit=None, concurrency=concurrency)


@pytest.mark.parametrize("chunk_limit", [0, -1])
def test_upload_form_rejects_nonpositive_chunk_limit(chunk_limit: int) -> None:
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        extraction_config_from_upload_form(chunk_limit=chunk_limit)
