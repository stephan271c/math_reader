from __future__ import annotations

import pytest

from app.rag.drafts import RagChunkDraft


@pytest.mark.parametrize(
    ("field_kwargs", "message_fragment"),
    [
        ({"markdown_start_offset": 10, "markdown_end_offset": 10}, "less than"),
        ({"markdown_start_offset": True}, "markdown_start_offset"),
        ({"markdown_end_offset": 1.0}, "markdown_end_offset"),
    ],
)
def test_minimal_chunk_contract_rejects_invalid_markdown_span(
    field_kwargs: dict[str, object],
    message_fragment: str,
) -> None:
    values = {
        "markdown_start_offset": 0,
        "markdown_end_offset": 10,
        **field_kwargs,
    }

    with pytest.raises(ValueError) as exc_info:
        RagChunkDraft(
            chunk_id="chunk_bad",
            text="bad chunk",
            search_text="bad chunk",
            **values,
        )

    message = str(exc_info.value)
    assert message_fragment in message
