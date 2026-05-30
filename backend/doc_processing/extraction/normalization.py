from __future__ import annotations

from pathlib import Path
from typing import Any

from doc_processing.llm_io.payloads import normalize_llm_payload

STATEMENT_TYPES = {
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

REFERENCE_KINDS = {"absolute", "relative", "semantic"}


def _is_optional_string(value: Any) -> bool:
    return value is None or isinstance(value, str)


def _validate_reference_item(
    item: Any, *, statement_index: int, reference_index: int
) -> None:
    if not isinstance(item, dict):
        raise ValueError(
            f"Statement {statement_index} reference {reference_index} is not an object"
        )

    expected_keys = {"raw", "kind", "citation", "target"}
    actual_keys = set(item)
    if actual_keys != expected_keys:
        raise ValueError(
            f"Statement {statement_index} reference {reference_index} keys mismatch: "
            f"expected {sorted(expected_keys)}, got {sorted(actual_keys)}"
        )

    if not isinstance(item.get("raw"), str):
        raise ValueError(
            f"Statement {statement_index} reference {reference_index} raw is not a string"
        )
    if item.get("kind") not in REFERENCE_KINDS:
        raise ValueError(
            f"Statement {statement_index} reference {reference_index} has invalid kind"
        )
    if not _is_optional_string(item.get("citation")):
        raise ValueError(
            f"Statement {statement_index} reference {reference_index} citation is not string|null"
        )
    if not _is_optional_string(item.get("target")):
        raise ValueError(
            f"Statement {statement_index} reference {reference_index} target is not string|null"
        )


def _validate_statement_item(item: Any, *, statement_index: int) -> None:
    if not isinstance(item, dict):
        raise ValueError(f"Statement {statement_index} is not an object")

    expected_keys = {
        "type",
        "author_label",
        "system_number",
        "inferred",
        "statement",
        "proof",
        "equations",
        "references",
    }
    actual_keys = set(item)
    if actual_keys != expected_keys:
        raise ValueError(
            f"Statement {statement_index} keys mismatch: "
            f"expected {sorted(expected_keys)}, got {sorted(actual_keys)}"
        )

    if item.get("type") not in STATEMENT_TYPES:
        raise ValueError(
            f"Statement {statement_index} has invalid type: {item.get('type')!r}"
        )
    if not _is_optional_string(item.get("author_label")):
        raise ValueError(f"Statement {statement_index} author_label is not string|null")
    if not _is_optional_string(item.get("system_number")):
        raise ValueError(
            f"Statement {statement_index} system_number is not string|null"
        )
    if not isinstance(item.get("inferred"), bool):
        raise ValueError(f"Statement {statement_index} inferred is not boolean")
    if not isinstance(item.get("statement"), str):
        raise ValueError(f"Statement {statement_index} statement is not a string")
    if not _is_optional_string(item.get("proof")):
        raise ValueError(f"Statement {statement_index} proof is not string|null")

    equations = item.get("equations")
    if not isinstance(equations, list) or not all(
        isinstance(equation, str) for equation in equations
    ):
        raise ValueError(f"Statement {statement_index} equations is not a string list")

    references = item.get("references")
    if not isinstance(references, list):
        raise ValueError(f"Statement {statement_index} references is not a list")
    for reference_index, reference in enumerate(references):
        _validate_reference_item(
            reference, statement_index=statement_index, reference_index=reference_index
        )


def _normalize_response_data(response: Any) -> list[Any]:
    if isinstance(response, list):
        return response
    if isinstance(response, dict):
        if "statements" in response or "results" in response:
            legacy_keys = sorted({"statements", "results"} & set(response))
            raise ValueError(
                "Normalized extraction response uses legacy wrapper key(s) "
                f"{legacy_keys}; expected a list response"
            )
        raise ValueError(
            "Normalized extraction response must be a statement list; "
            f"got object keys: {sorted(response)}"
        )
    raise ValueError(
        f"Normalized extraction response is not a list: {type(response).__name__}"
    )


def normalize_extraction_completion(
    source_file: Path, completion: dict[str, Any]
) -> dict[str, Any]:
    normalized = normalize_llm_payload(
        {
            "source_file": str(source_file),
            "raw_completion": completion,
        }
    )
    raw_items = _normalize_response_data(normalized.get("response"))
    normalized["response"] = raw_items
    for statement_index, item in enumerate(raw_items):
        _validate_statement_item(item, statement_index=statement_index)
    return normalized
