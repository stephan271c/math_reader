from __future__ import annotations

from app.ingestion.ocr_providers.mineru import MineruProvider
from tests.app.ingestion.mineru_provider_scenarios import (
    _block,
    _RawOutputRunner,
    _spans,
    _text,
)


async def test_provider_normalizes_runner_output_and_carries_metadata() -> None:
    runner = _RawOutputRunner(
        content_list=(
            [
                [
                    _block(
                        "paragraph",
                        _spans("paragraph_content", _text("line one")),
                    )
                ]
            ]
        ),
    )
    provider = MineruProvider(runner)

    result = await provider.parse_pdf(b"pdf")

    assert provider.identity.diagnostic_fields() == {
        "ocr_provider": "mineru",
        "ocr_provider_version": "3.4.0",
    }
    assert result.provider_metadata.diagnostic_fields() == {
        "ocr_method": "auto",
        "ocr_backend": "hybrid-engine",
        "ocr_effort": "medium",
        "ocr_content_list_version": "v2",
    }
    assert result.diagnostic_summary_fields() == {
        "markdown_char_count": 8,
        "page_count": 1,
        "block_count": 1,
        "ocr_method": "auto",
        "ocr_backend": "hybrid-engine",
        "ocr_effort": "medium",
        "ocr_content_list_version": "v2",
    }
