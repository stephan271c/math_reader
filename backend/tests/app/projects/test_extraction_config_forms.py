from __future__ import annotations

import pytest

from app.projects.extraction_config_forms import extraction_config_from_upload_form


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (
            {
                "api_key": " ",
                "model": "",
                "provider": "\t",
                "base_url": " ",
                "chunk_limit": None,
                "reasoning_effort": "",
            },
            None,
        ),
        (
            {
                "api_key": "test-key",
                "model": "test-model",
                "provider": " ",
                "base_url": "https://llm.test/v1",
                "chunk_limit": 10000,
                "reasoning_effort": None,
            },
            {
                "api_key": "test-key",
                "model": "test-model",
                "provider": None,
                "base_url": "https://llm.test/v1",
                "chunk_limit": 10000,
                "reasoning_effort": None,
            },
        ),
    ],
)
def test_upload_form_extraction_config_normalizes_blank_values(
    fields: dict[str, object],
    expected: dict[str, object] | None,
) -> None:
    config = extraction_config_from_upload_form(
        api_key=fields["api_key"],  # type: ignore[arg-type]
        model=fields["model"],  # type: ignore[arg-type]
        provider=fields["provider"],  # type: ignore[arg-type]
        base_url=fields["base_url"],  # type: ignore[arg-type]
        chunk_limit=fields["chunk_limit"],  # type: ignore[arg-type]
        reasoning_effort=fields["reasoning_effort"],  # type: ignore[arg-type]
    )

    if expected is None:
        assert config is None
        return

    assert config is not None
    assert config.model_dump() == expected
