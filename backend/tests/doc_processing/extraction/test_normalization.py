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
from doc_processing.llm_io.text_generation import TextGenerationResult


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


def test_protocol_neutral_text_result_preserves_extraction_contract() -> None:
    text = json.dumps([_statement()])

    normalized = normalize_extraction_completion(
        Path("chunk_001.md"),
        TextGenerationResult(
            text=text,
            model="responses-model",
            usage={"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
            finish_reason="completed",
            reasoning=[{"type": "reasoning", "text": "checked"}],
            api_protocol="responses",
        ),
    )

    assert normalized == {
        "source_file": "chunk_001.md",
        "model": "responses-model",
        "api_protocol": "responses",
        "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
        "finish_reason": "completed",
        "reasoning": [{"type": "reasoning", "text": "checked"}],
        "raw_response_chars": len(text),
        "response": [_statement()],
    }
    assert set(normalized["response"][0]["references"][0]) == {
        "raw",
        "kind",
        "citation",
        "target",
    }


def test_response_envelope_becomes_canonical_statement_array() -> None:
    normalized = normalize_extraction_completion(
        Path("chunk.md"),
        _completion({"response": [_statement()]}),
    )
    assert normalized["response"] == [_statement()]
    assert as_normalized_extraction_payload(normalized) == normalized


def test_valid_empty_response_is_successful() -> None:
    normalized = normalize_extraction_completion(
        Path("chunk.md"),
        _completion([]),
    )

    assert normalized["response"] == []


def test_complete_singleton_becomes_canonical_statement_array() -> None:
    completion = _completion(_statement())
    normalized = normalize_extraction_completion(Path("chunk.md"), completion)
    assert normalized["response"] == [_statement()]
    assert as_normalized_extraction_payload(normalized) == normalized


def test_truncated_array_inner_statement_is_malformed_not_singleton() -> None:
    statement = json.dumps(_statement())
    completion = _completion([])
    completion["choices"][0]["message"]["content"] = f'[{statement}, {{"type":'

    with pytest.raises(ExtractionOutputContractError) as exc_info:
        normalize_extraction_completion(
            Path("chunk.md"),
            completion,
        )

    assert exc_info.value.reason is ExtractionOutputFailureReason.MALFORMED_JSON
    assert exc_info.value.parse_provenance == "inner_candidate"
    assert exc_info.value.parsed_top_level_type == "object"


def test_surrounded_response_envelope_diagnostics_count_statement_candidates() -> None:
    completion = _completion([])
    envelope = json.dumps({"response": [_statement()]})
    completion["choices"][0]["message"]["content"] = f"prefix {envelope} trailing"

    attempt = classify_extraction_completion(Path("chunk.md"), completion)
    assert attempt.payload["response"] == [_statement()]
    assert attempt.raw_candidate_count == 1
    assert attempt.admitted_candidate_count == 1


def test_invalid_json_escape_preserves_latex_after_repair() -> None:
    completion = _completion([_statement(statement=r"Theorem. $\alpha$.")])
    content = completion["choices"][0]["message"]["content"]
    completion["choices"][0]["message"]["content"] = content.replace(
        r"\\alpha",
        r"\alpha",
    )

    attempt = classify_extraction_completion(Path("chunk.md"), completion)

    assert attempt.payload["response"] == [_statement(statement=r"Theorem. $\alpha$.")]
    assert attempt.parse_provenance == "repaired_response"


def test_unsupported_top_level_has_no_repaired_candidate_count() -> None:
    with pytest.raises(ExtractionOutputContractError) as exc_info:
        normalize_extraction_completion(Path("chunk.md"), _completion("not candidates"))

    assert exc_info.value.reason is ExtractionOutputFailureReason.UNSUPPORTED_TOP_LEVEL
    assert exc_info.value.repaired_optional_candidate_count is None


def test_invalid_json_escape_in_fence_preserves_latex_after_repair() -> None:
    completion = _completion([_statement(statement=r"Theorem. $\alpha$.")])
    content = completion["choices"][0]["message"]["content"].replace(
        r"\\alpha",
        r"\alpha",
    )
    completion["choices"][0]["message"]["content"] = f"```json\n{content}\n```"

    attempt = classify_extraction_completion(Path("chunk.md"), completion)

    assert attempt.payload["response"] == [_statement(statement=r"Theorem. $\alpha$.")]
    assert attempt.parse_provenance == "repaired_fence"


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


def test_malformed_optional_entries_preserve_valid_siblings() -> None:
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
                    equations=["(1.1)", 2],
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
    assert statement["equations"] == ["(1.1)"]
    assert statement["references"] == [valid_reference]
    assert as_normalized_extraction_payload(normalized) == normalized


def test_provider_reference_variations_keep_exact_canonical_fields() -> None:
    normalized = normalize_extraction_completion(
        Path("chunk.md"),
        _completion(
            [
                _statement(
                    references=[
                        {"raw": "Lemma 1", "kind": " ABSOLUTE ", "extra": "ignored"},
                        {
                            "raw": "Lemma 2",
                            "kind": "absolute",
                            "citation": [],
                            "target": {},
                        },
                        {"kind": "absolute"},
                        42,
                    ]
                ),
            ]
        ),
    )
    assert normalized["response"][0]["references"] == [
        {"raw": "Lemma 1", "kind": "absolute", "citation": None, "target": None},
    ]
    assert as_normalized_extraction_payload(normalized) == normalized


@pytest.mark.parametrize(
    ("statement_type", "inferred", "expected_inferred"),
    [
        (" theorem ", " false ", False),
        ("THEOREM", "TRUE", True),
    ],
)
def test_provider_scalar_variations_do_not_widen_canonical_schema(
    statement_type,
    inferred,
    expected_inferred,
) -> None:
    raw_statement = _statement(type=statement_type, inferred=inferred)
    normalized = normalize_extraction_completion(
        Path("chunk.md"),
        _completion([raw_statement]),
    )
    assert normalized["response"] == [_statement(inferred=expected_inferred)]
    assert as_normalized_extraction_payload(normalized) == normalized
    with pytest.raises(ValueError):
        as_normalized_extraction_payload(_normalized_payload(response=[raw_statement]))


@pytest.mark.parametrize("inferred", [None, 0, 1, "yes", "unknown"])
def test_provider_inferred_flag_is_not_guessed(inferred) -> None:
    with pytest.raises(ExtractionOutputContractError):
        normalize_extraction_completion(
            Path("chunk.md"),
            _completion([_statement(inferred=inferred)]),
        )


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


@pytest.mark.parametrize(
    "wrapper",
    [
        "Here are the statements: {json}",
        "No additional statements.\n```json\n{json}\n```\nDone.",
    ],
)
@pytest.mark.parametrize("response", [[], [_statement()]])
def test_surrounding_prose_preserves_complete_array(wrapper, response) -> None:
    completion = _completion(response)
    completion["choices"][0]["message"]["content"] = wrapper.format(
        json=json.dumps(response)
    )
    attempt = classify_extraction_completion(Path("chunk.md"), completion)
    assert attempt.payload["response"] == response
    assert attempt.parse_provenance == "surrounded_response"


@pytest.mark.parametrize("suffix", [", {", ', {"type":', "\n[", "\n[]"])
def test_surrounding_prose_does_not_hide_unfinished_or_multiple_documents(
    suffix,
) -> None:
    completion = _completion([])
    completion["choices"][0]["message"]["content"] = (
        "Results: " + json.dumps([_statement()]) + suffix
    )
    with pytest.raises(ExtractionOutputContractError) as exc_info:
        classify_extraction_completion(Path("chunk.md"), completion)
    assert exc_info.value.reason is ExtractionOutputFailureReason.MALFORMED_JSON
