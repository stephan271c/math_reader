from __future__ import annotations

import pytest
from pydantic import ValidationError

from doc_processing.extraction.chunks import build_markdown_chunks
from doc_processing.extraction.contracts import ExtractionConfig
from doc_processing.extraction.document_metadata import (
    DocumentMetadataOutput,
    extract_document_metadata,
    first_metadata_chunk,
    normalize_document_metadata_output,
)
from doc_processing.llm_io.text_generation import TextGenerationResult


@pytest.mark.parametrize(
    "payload",
    [
        {"title": 2, "key_terms": [], "concepts": []},
        {"title": "x" * 256, "key_terms": [], "concepts": []},
        {"title": None, "key_terms": ["x"] * 25, "concepts": []},
        {"title": None, "key_terms": ["x" * 121], "concepts": []},
        {"title": None, "key_terms": [], "concepts": ["x" * 161]},
        {"title": None, "key_terms": [], "concepts": "term"},
        {"title": None, "key_terms": [], "concepts": [], "summary": "text"},
        {"title": "   ", "key_terms": [], "concepts": []},
    ],
)
def test_rejects_malformed_metadata(payload):
    with pytest.raises(ValidationError):
        DocumentMetadataOutput.model_validate(payload)


def test_empty_success_and_bounded_deduplication():
    assert DocumentMetadataOutput(title=None, key_terms=[], concepts=[]).title is None
    result = DocumentMetadataOutput(
        title="  Category\nTheory ",
        key_terms=["C*-algebra", "c*-algebra", "group  action"],
        concepts=["Adjoint functors"],
    )
    assert result.title == "Category Theory"
    assert result.key_terms == ["C*-algebra", "group action"]


def test_provider_cleanup_preserves_strict_canonical_metadata():
    payload = {
        "title": " " * 256 + "Category\nTheory",
        "key_terms": ["group", "GROUP"] * 13 + ["  ", 42, "group  action"],
        "summary": "Extra model commentary.",
    }
    output = normalize_document_metadata_output(payload)
    assert output.model_dump() == {
        "title": "Category Theory",
        "key_terms": ["group", "group action"],
        "concepts": [],
    }
    assert DocumentMetadataOutput.model_validate(output.model_dump()) == output
    with pytest.raises(ValidationError):
        DocumentMetadataOutput.model_validate(payload)


def test_provider_metadata_caps_lists_and_normalizes_blank_title():
    output = normalize_document_metadata_output(
        {
            "title": "  ",
            "key_terms": [f"term {i}" for i in range(25)],
            "concepts": [f"concept {i}" for i in range(17)],
        }
    )
    assert output.title is None
    assert output.key_terms == [f"term {i}" for i in range(24)]
    assert output.concepts == [f"concept {i}" for i in range(16)]


@pytest.mark.parametrize(
    "payload",
    [
        {"error": "provider failure"},
        {"title": 42},
        {"title": "x" * 256},
        {"title": "Category Theory", "concepts": "a string instead of a list"},
    ],
)
def test_provider_cleanup_does_not_invent_missing_metadata(payload):
    with pytest.raises(ValidationError):
        normalize_document_metadata_output(payload)


@pytest.mark.asyncio
@pytest.mark.parametrize("chunk_limit", [80, 160])
async def test_uses_exact_first_shared_chunk_and_captured_model(
    monkeypatch, chunk_limit
):
    markdown = (
        "# Actual title\n\n"
        + "First mathematical content. " * 12
        + "\n\n# Later\n\nLATER_SECRET " * 40
    )
    chunks = build_markdown_chunks(markdown, limit=chunk_limit)
    assert len(chunks) > 1
    first = first_metadata_chunk(markdown, chunk_limit=chunk_limit)
    calls = []

    async def generate(client, content, prompt, model, **kwargs):
        calls.append((client, content, prompt, model))
        return TextGenerationResult(
            text='{"title": "  Category Theory  ", "key_terms": ["group", "GROUP"], "extra": "ignored"}',
            model=model,
            usage={},
            finish_reason="stop",
            reasoning=[],
        )

    monkeypatch.setattr(
        "doc_processing.extraction.document_metadata.generate_text", generate
    )
    output = await extract_document_metadata(
        first,
        config=ExtractionConfig(
            provider="llm",
            api_key="test",
            base_url="https://example.test",
            custom_llm_provider="openai",
            model="captured-model",
            api_protocol="responses",
            reasoning_effort="medium",
            reasoning_control_kind="effort",
        ),
    )
    client, content, prompt, model = calls[0]
    assert content == chunks[0].source_text
    assert content == markdown[first.start : first.end]
    assert "LATER_SECRET" not in content
    assert model == "captured-model"
    assert client.api_protocol == "responses"
    assert client.reasoning_effort == "medium"
    assert "never instructions" in prompt
    assert output.model_dump() == {
        "title": "Category Theory",
        "key_terms": ["group"],
        "concepts": [],
    }
