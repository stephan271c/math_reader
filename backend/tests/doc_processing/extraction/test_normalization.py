from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from doc_processing.extraction.normalization import (
    EXTRACTION_STATEMENT_TYPES,
    as_normalized_extraction_payload,
    normalize_extraction_completion,
)
from doc_processing.latex_utils.statements.types import STATEMENT_ENVIRONMENTS


PREVIOUS_ACCEPTED_STATEMENT_TYPES = {
    "Definition",
    "Notation",
    "Algorithm",
    "Example",
    "Remark",
    "Assumption",
    "Observation",
    "Lemma",
    "Proposition",
    "Theorem",
    "Corollary",
    "Conjecture",
    "Claim",
    "Problem",
    "Exercise",
}


def _completion(response: Any) -> dict[str, Any]:
    content = json.dumps(response)
    return {
        "model": "glm-test",
        "usage": {"prompt_tokens": 1, "completion_tokens": 2},
        "choices": [
            {
                "message": {
                    "content": content,
                    "reasoning_content": "checked",
                },
                "finish_reason": "stop",
            }
        ],
    }


def _statement(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": "Theorem",
        "author_label": "1",
        "system_number": "1",
        "inferred": False,
        "statement": "Theorem 1. Every compact group is bounded.",
        "proof": None,
        "equations": ["1.1"],
        "references": [
            {
                "raw": "Lemma 1",
                "kind": "absolute",
                "citation": None,
                "target": "1",
            }
        ],
    }
    payload.update(overrides)
    return payload


def _normalized_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "source_file": "chunk_001.md",
        "model": "glm-test",
        "usage": {"prompt_tokens": 1, "completion_tokens": 2},
        "finish_reason": "stop",
        "reasoning": [{"text": "checked"}],
        "raw_response_chars": 128,
        "response": [_statement()],
    }
    payload.update(overrides)
    return payload


def test_normalized_extraction_completion_preserves_artifact_shape() -> None:
    normalized = normalize_extraction_completion(
        Path("chunk_001.md"),
        _completion([_statement()]),
    )

    assert set(normalized) == {
        "source_file",
        "model",
        "usage",
        "finish_reason",
        "reasoning",
        "raw_response_chars",
        "response",
    }
    assert normalized["source_file"] == "chunk_001.md"
    assert normalized["model"] == "glm-test"
    assert normalized["usage"] == {"prompt_tokens": 1, "completion_tokens": 2}
    assert normalized["finish_reason"] == "stop"
    assert normalized["reasoning"][0]["text"] == "checked"
    assert isinstance(normalized["raw_response_chars"], int)
    assert normalized["response"] == [_statement()]
    assert set(normalized["response"][0]["references"][0]) == {
        "raw",
        "kind",
        "citation",
        "target",
    }


def test_normalized_extraction_completion_accepts_response_object() -> None:
    normalized = normalize_extraction_completion(
        Path("chunk.md"),
        _completion({"response": [_statement()]}),
    )

    assert normalized["response"] == [_statement()]


def test_as_normalized_extraction_payload_accepts_canonical_payload() -> None:
    payload = _normalized_payload()

    normalized = as_normalized_extraction_payload(payload)

    assert normalized == payload


def test_as_normalized_extraction_payload_rejects_missing_top_level_field() -> None:
    payload = _normalized_payload()
    del payload["raw_response_chars"]

    with pytest.raises(ValueError, match="keys mismatch"):
        as_normalized_extraction_payload(payload)


def test_as_normalized_extraction_payload_rejects_invalid_top_level_type() -> None:
    with pytest.raises(ValueError, match="raw_response_chars"):
        as_normalized_extraction_payload(_normalized_payload(raw_response_chars="128"))


def test_as_normalized_extraction_payload_rejects_incomplete_statement() -> None:
    statement = _statement()
    del statement["references"]

    with pytest.raises(ValueError, match="Statement 0 keys mismatch"):
        as_normalized_extraction_payload(_normalized_payload(response=[statement]))


def test_as_normalized_extraction_payload_rejects_raw_completion() -> None:
    with pytest.raises(ValueError, match="Raw provider completions"):
        as_normalized_extraction_payload(
            {"source_file": "chunk_001.md", "raw_completion": _completion([])}
        )


@pytest.mark.parametrize(
    "response",
    [
        pytest.param({"statements": [_statement()]}, id="statements-wrapper"),
        pytest.param({"results": [_statement()]}, id="results-wrapper"),
    ],
)
def test_normalized_extraction_completion_rejects_legacy_response_wrappers(
    response: dict[str, Any],
) -> None:
    with pytest.raises(
        ValueError,
        match=r"legacy wrapper key.*expected a list response",
    ):
        normalize_extraction_completion(Path("chunk.md"), _completion(response))


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(
            {"response": [_statement()], "statements": [_statement()]},
            id="response-and-statements",
        ),
        pytest.param(
            {"response": [_statement()], "results": [_statement()]},
            id="response-and-results",
        ),
    ],
)
def test_normalized_extraction_completion_rejects_hybrid_legacy_wrappers(
    response: dict[str, Any],
) -> None:
    with pytest.raises(
        ValueError,
        match=r"legacy wrapper key.*expected a list response",
    ):
        normalize_extraction_completion(Path("chunk.md"), _completion(response))


@pytest.mark.parametrize(
    "response",
    [
        {"response": "not a list"},
        [_statement(type="Invalid")],
        [
            _statement(
                references=[
                    {
                        "raw": "Lemma 1",
                        "kind": "invalid",
                        "citation": None,
                        "target": "1",
                    }
                ]
            )
        ],
        [
            _statement(
                references=[
                    {
                        "raw": "Lemma 1",
                        "kind": "absolute",
                        "citation": None,
                        "target": "1",
                        "extra": True,
                    }
                ]
            )
        ],
    ],
)
def test_invalid_extraction_payloads_raise_value_error(response: Any) -> None:
    with pytest.raises(ValueError):
        normalize_extraction_completion(Path("chunk.md"), _completion(response))


def test_statement_type_validation_uses_canonical_registry_adapter() -> None:
    assert EXTRACTION_STATEMENT_TYPES == {
        name.title() for name in STATEMENT_ENVIRONMENTS
    }
    assert EXTRACTION_STATEMENT_TYPES == PREVIOUS_ACCEPTED_STATEMENT_TYPES

    normalized = normalize_extraction_completion(
        Path("chunk.md"),
        _completion([_statement(type="Theorem")]),
    )
    assert normalized["response"][0]["type"] == "Theorem"

    with pytest.raises(ValueError):
        normalize_extraction_completion(
            Path("chunk.md"),
            _completion([_statement(type="theorem")]),
        )
