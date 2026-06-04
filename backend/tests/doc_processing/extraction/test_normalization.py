from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from doc_processing.extraction.normalization import (
    EXTRACTION_STATEMENT_TYPES,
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
