from __future__ import annotations

from app.projects.extraction_config_forms import extraction_config_from_upload_form


def test_upload_form_extraction_config_blank_values_are_absent() -> None:
    assert (
        extraction_config_from_upload_form(
            api_key=" ",
            model="",
            provider="\t",
            base_url=" ",
            chunk_limit=None,
            reasoning_effort="",
        )
        is None
    )


def test_upload_form_extraction_config_omits_blank_provider() -> None:
    config = extraction_config_from_upload_form(
        api_key="test-key",
        model="test-model",
        provider=" ",
        base_url="https://llm.test/v1",
        chunk_limit=10000,
    )

    assert config is not None
    assert config.provider is None
    assert config.api_key == "test-key"
    assert config.model == "test-model"
    assert config.base_url == "https://llm.test/v1"
    assert config.chunk_limit == 10000
