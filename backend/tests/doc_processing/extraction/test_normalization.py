from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from doc_processing.extraction.contracts import DEFAULT_EXTRACTION_PROMPT_FILE
from doc_processing.extraction.normalization import (
    EXTRACTION_STATEMENT_TYPES,
    ExtractionOutputContractError,
    ExtractionOutputFailureReason,
    as_normalized_extraction_payload,
    classify_extraction_completion,
    normalize_extraction_completion,
)
from doc_processing.latex_utils.statements.types import STATEMENT_ENVIRONMENTS


EXPECTED_ACCEPTED_STATEMENT_TYPES = {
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
    "Axiom",
    "Construction",
    "Convention",
    "Question",
    "Other",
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


@pytest.mark.parametrize(
    "response",
    [
        pytest.param([], id="bare-array"),
        pytest.param({"response": []}, id="response-envelope"),
    ],
)
def test_valid_empty_response_is_successful(response: object) -> None:
    normalized = normalize_extraction_completion(
        Path("chunk.md"),
        _completion(response),
    )

    assert normalized["response"] == []


def test_complete_singleton_requires_first_attempt_retry_but_is_accepted_second() -> (
    None
):
    completion = _completion(_statement())

    with pytest.raises(ExtractionOutputContractError) as exc_info:
        normalize_extraction_completion(Path("chunk.md"), completion)

    assert (
        exc_info.value.reason is ExtractionOutputFailureReason.SINGLETON_REQUIRES_RETRY
    )
    assert normalize_extraction_completion(
        Path("chunk.md"),
        completion,
        allow_singleton=True,
    )["response"] == [_statement()]


def test_truncated_array_inner_statement_is_malformed_not_singleton() -> None:
    statement = json.dumps(_statement())
    completion = _completion([])
    completion["choices"][0]["message"]["content"] = f'[{statement}, {{"type":'

    with pytest.raises(ExtractionOutputContractError) as exc_info:
        normalize_extraction_completion(
            Path("chunk.md"),
            completion,
            allow_singleton=True,
        )

    assert exc_info.value.reason is ExtractionOutputFailureReason.MALFORMED_JSON
    assert exc_info.value.parse_provenance == "inner_candidate"
    assert exc_info.value.parsed_top_level_type == "object"


def test_inner_response_envelope_diagnostics_count_statement_candidates() -> None:
    completion = _completion([])
    envelope = json.dumps({"response": [_statement()]})
    completion["choices"][0]["message"]["content"] = f"prefix {envelope} trailing"

    with pytest.raises(ExtractionOutputContractError) as exc_info:
        normalize_extraction_completion(Path("chunk.md"), completion)

    assert exc_info.value.reason is ExtractionOutputFailureReason.MALFORMED_JSON
    assert exc_info.value.raw_candidate_count == 1
    assert exc_info.value.admitted_candidate_count == 1


def test_invalid_json_escape_is_retryable_instead_of_silently_repaired() -> None:
    completion = _completion([_statement(statement=r"Theorem. $\alpha$.")])
    content = completion["choices"][0]["message"]["content"]
    completion["choices"][0]["message"]["content"] = content.replace(
        r"\\alpha",
        r"\alpha",
    )

    with pytest.raises(ExtractionOutputContractError) as exc_info:
        normalize_extraction_completion(Path("chunk.md"), completion)

    assert exc_info.value.reason is ExtractionOutputFailureReason.MALFORMED_JSON
    assert exc_info.value.parse_provenance == "repaired_response"
    assert exc_info.value.repaired_optional_candidate_count is None


def test_unsupported_top_level_has_no_repaired_candidate_count() -> None:
    with pytest.raises(ExtractionOutputContractError) as exc_info:
        normalize_extraction_completion(Path("chunk.md"), _completion("not candidates"))

    assert exc_info.value.reason is ExtractionOutputFailureReason.UNSUPPORTED_TOP_LEVEL
    assert exc_info.value.repaired_optional_candidate_count is None


def test_invalid_json_escape_in_fence_is_retryable() -> None:
    completion = _completion([_statement(statement=r"Theorem. $\alpha$.")])
    content = completion["choices"][0]["message"]["content"].replace(
        r"\\alpha",
        r"\alpha",
    )
    completion["choices"][0]["message"]["content"] = f"```json\n{content}\n```"

    with pytest.raises(ExtractionOutputContractError) as exc_info:
        normalize_extraction_completion(Path("chunk.md"), completion)

    assert exc_info.value.reason is ExtractionOutputFailureReason.MALFORMED_JSON
    assert exc_info.value.parse_provenance == "repaired_fence"


@pytest.mark.parametrize("finish_reason", ["length", "tool_calls"])
def test_incomplete_finish_reason_rejects_parseable_prefix(
    finish_reason: str,
) -> None:
    completion = _completion([_statement()])
    completion["choices"][0]["finish_reason"] = finish_reason

    with pytest.raises(ExtractionOutputContractError) as exc_info:
        normalize_extraction_completion(Path("chunk.md"), completion)

    assert (
        exc_info.value.reason is ExtractionOutputFailureReason.INCOMPLETE_FINISH_REASON
    )
    assert exc_info.value.finish_reason == finish_reason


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


def test_as_normalized_extraction_payload_rejects_blank_statement() -> None:
    with pytest.raises(ValueError, match="statement is empty"):
        as_normalized_extraction_payload(
            _normalized_payload(response=[_statement(statement="  ")])
        )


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


def test_invalid_response_envelope_remains_strict() -> None:
    with pytest.raises(ValueError):
        normalize_extraction_completion(
            Path("chunk.md"),
            _completion({"response": "not a list"}),
        )


def test_partially_invalid_candidates_fail_atomically() -> None:
    first = _statement(system_number="1")
    last = _statement(type="Lemma", system_number="3")

    with pytest.raises(ExtractionOutputContractError) as exc_info:
        normalize_extraction_completion(
            Path("chunk.md"),
            _completion([first, _statement(type="Invalid"), last]),
        )

    assert exc_info.value.reason is ExtractionOutputFailureReason.INVALID_CANDIDATES
    assert exc_info.value.raw_candidate_count == 3
    assert exc_info.value.admitted_candidate_count == 2


def test_malformed_optional_fields_are_emptied_locally() -> None:
    valid_reference = {
        "raw": "Lemma 1",
        "kind": "absolute",
        "citation": None,
        "target": "1",
    }

    attempt = classify_extraction_completion(
        Path("chunk.md"),
        _completion(
            [
                _statement(
                    author_label={"unexpected": True},
                    system_number=[],
                    proof={"unexpected": True},
                    equations=["x = 1", 2],
                    unexpected_extra="ignored",
                    references=[
                        valid_reference,
                        {**valid_reference, "kind": "invalid"},
                    ],
                )
            ]
        ),
    )

    normalized = attempt.payload
    assert attempt.repaired_optional_candidate_count == 1
    statement = normalized["response"][0]
    assert statement["author_label"] is None
    assert statement["system_number"] is None
    assert statement["proof"] is None
    assert statement["equations"] == []
    assert statement["references"] == []


def test_all_invalid_candidates_are_not_treated_as_valid_empty_output() -> None:
    with pytest.raises(ExtractionOutputContractError) as exc_info:
        normalize_extraction_completion(
            Path("chunk.md"),
            _completion(
                [
                    _statement(type="Invalid"),
                    _statement(type=["Theorem"]),
                    "not an object",
                ]
            ),
        )

    assert exc_info.value.reason is ExtractionOutputFailureReason.INVALID_CANDIDATES
    assert exc_info.value.raw_candidate_count == 3
    assert exc_info.value.admitted_candidate_count == 0


def test_statement_type_validation_uses_canonical_registry_adapter() -> None:
    assert EXTRACTION_STATEMENT_TYPES == {
        name.title() for name in STATEMENT_ENVIRONMENTS
    }
    assert EXTRACTION_STATEMENT_TYPES == EXPECTED_ACCEPTED_STATEMENT_TYPES

    normalized = normalize_extraction_completion(
        Path("chunk.md"),
        _completion([_statement(type="Theorem"), _statement(type="Other")]),
    )
    assert normalized["response"][0]["type"] == "Theorem"
    assert normalized["response"][1]["type"] == "Other"

    with pytest.raises(ExtractionOutputContractError) as exc_info:
        normalize_extraction_completion(
            Path("chunk.md"),
            _completion([_statement(type="theorem")]),
        )
    assert exc_info.value.reason is ExtractionOutputFailureReason.INVALID_CANDIDATES


def test_extraction_prompt_is_canonical_subset_without_neutral_other() -> None:
    prompt = DEFAULT_EXTRACTION_PROMPT_FILE.read_text(encoding="utf-8")
    type_row = next(
        line for line in prompt.splitlines() if line.startswith("| `type` |")
    )

    prompt_types = set(re.findall(r"`([A-Z][A-Za-z]+)`", type_row))

    assert prompt_types < EXTRACTION_STATEMENT_TYPES
    assert EXTRACTION_STATEMENT_TYPES - prompt_types == {"Other"}
    # TeX enrichment needs neutral Other when preserved source identity and a
    # matched LLM type disagree; the prompt need not request that fallback.
    assert "Other" not in prompt_types
    for statement_type in prompt_types:
        normalized = normalize_extraction_completion(
            Path("chunk.md"),
            _completion([_statement(type=statement_type)]),
        )
        assert normalized["response"][0]["type"] == statement_type
