"""Normalize provider candidates and validate cached extraction payloads.

Provider candidate data is admitted best effort before statement identities are
assigned. Cached payloads and fixtures remain strict pipeline-owned contracts.
"""

from __future__ import annotations

from collections.abc import Mapping
import logging
from pathlib import Path
from typing import Any, cast

from doc_processing.extraction.contracts import (
    ExtractedStatementPayload,
    NormalizedExtractionPayload,
)
from doc_processing.latex_utils.statements.types import STATEMENT_ENVIRONMENTS
from doc_processing.llm_io.payloads import parse_provider_completion_payload

EXTRACTION_STATEMENT_TYPES = frozenset(
    canonical.title() for canonical in STATEMENT_ENVIRONMENTS
)

REFERENCE_KINDS = {"absolute", "relative", "semantic"}
NORMALIZED_EXTRACTION_PAYLOAD_KEYS = {
    "source_file",
    "model",
    "usage",
    "finish_reason",
    "reasoning",
    "raw_response_chars",
    "response",
}

logger = logging.getLogger(__name__)


def _is_optional_string(value: Any) -> bool:
    return value is None or isinstance(value, str)


def _validate_reference_item(
    item: Any, *, statement_index: int, reference_index: int
) -> None:
    if type(item) is not dict:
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
    kind = item.get("kind")
    if not isinstance(kind, str) or kind not in REFERENCE_KINDS:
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
    if type(item) is not dict:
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

    # Statement types use the title-cased canonical labels exposed to the
    # app layer; accepting ad hoc labels here would fork statement identity.
    if item.get("type") not in EXTRACTION_STATEMENT_TYPES:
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
    statement = item.get("statement")
    if not isinstance(statement, str):
        raise ValueError(f"Statement {statement_index} statement is not a string")
    if not statement.strip():
        raise ValueError(f"Statement {statement_index} statement is empty")
    if not _is_optional_string(item.get("proof")):
        raise ValueError(f"Statement {statement_index} proof is not string|null")

    equations = item.get("equations")
    if type(equations) is not list or not all(
        isinstance(equation, str) for equation in equations
    ):
        raise ValueError(f"Statement {statement_index} equations is not a string list")

    references = item.get("references")
    if type(references) is not list:
        raise ValueError(f"Statement {statement_index} references is not a list")
    for reference_index, reference in enumerate(references):
        _validate_reference_item(
            reference, statement_index=statement_index, reference_index=reference_index
        )


def _admit_provider_statement(
    item: Any,
    *,
    statement_index: int,
) -> ExtractedStatementPayload | None:
    """Admit one untrusted provider candidate without weakening cached payloads."""

    if type(item) is not dict:
        return None

    statement_type = item.get("type")
    statement = item.get("statement")
    inferred = item.get("inferred")
    if (
        not isinstance(statement_type, str)
        or statement_type not in EXTRACTION_STATEMENT_TYPES
        or not isinstance(statement, str)
        or not statement.strip()
        or not isinstance(inferred, bool)
    ):
        return None

    def optional_string(field_name: str) -> str | None:
        value = item.get(field_name)
        return value if isinstance(value, str) else None

    raw_equations = item.get("equations")
    equations = (
        list(raw_equations)
        if isinstance(raw_equations, list)
        and all(isinstance(equation, str) for equation in raw_equations)
        else []
    )

    references: list[dict[str, str | None]] = []
    raw_references = item.get("references")
    if isinstance(raw_references, list):
        references_valid = True
        for reference_index, reference in enumerate(raw_references):
            try:
                _validate_reference_item(
                    reference,
                    statement_index=statement_index,
                    reference_index=reference_index,
                )
            except ValueError:
                references_valid = False
                break
            references.append(dict(reference))
        if not references_valid:
            references = []

    admitted: dict[str, Any] = {
        "type": statement_type,
        "author_label": optional_string("author_label"),
        "system_number": optional_string("system_number"),
        "inferred": inferred,
        "statement": statement,
        "proof": optional_string("proof"),
        "equations": equations,
        "references": references,
    }
    return as_extracted_statement_payload(
        admitted,
        statement_index=statement_index,
    )


def as_extracted_statement_payload(
    item: dict[str, Any],
    *,
    statement_index: int,
) -> ExtractedStatementPayload:
    """Validate one pipeline-owned statement payload without repairing it."""

    _validate_statement_item(item, statement_index=statement_index)
    return cast(ExtractedStatementPayload, item)


def _normalize_response_data(
    response: Any, *, allow_response_object: bool = False
) -> list[Any]:
    if isinstance(response, list):
        return response
    if isinstance(response, dict):
        if "statements" in response or "results" in response:
            legacy_keys = sorted({"statements", "results"} & set(response))
            raise ValueError(
                "Normalized extraction response uses legacy wrapper key(s) "
                f"{legacy_keys}; expected a list response"
            )
        if allow_response_object and set(response) == {"response"}:
            raw_response = response.get("response")
            if isinstance(raw_response, list):
                return raw_response
            raise ValueError(
                "Normalized extraction response field 'response' "
                "is not a list; expected a list response"
            )
        raise ValueError(
            "Normalized extraction response must be a statement list; "
            f"got object keys: {sorted(response)}"
        )
    raise ValueError(
        f"Normalized extraction response is not a list: {type(response).__name__}"
    )


def _normalized_payload_from_completion(
    source_file: Path,
    completion: dict[str, Any],
) -> dict[str, Any]:
    normalized = parse_provider_completion_payload(completion)
    normalized["source_file"] = str(source_file)
    return {
        "source_file": normalized["source_file"],
        "model": normalized["model"],
        "usage": normalized["usage"],
        "finish_reason": normalized["finish_reason"],
        "reasoning": normalized["reasoning"],
        "raw_response_chars": normalized["raw_response_chars"],
        "response": normalized["response"],
    }


def normalize_extraction_completion(
    source_file: Path, completion: dict[str, Any]
) -> NormalizedExtractionPayload:
    """Convert one provider completion into a best-effort cached chunk payload."""

    normalized = _normalized_payload_from_completion(source_file, completion)
    raw_items = _normalize_response_data(
        normalized.get("response"), allow_response_object=True
    )
    response = [
        admitted
        for statement_index, item in enumerate(raw_items)
        if (
            admitted := _admit_provider_statement(
                item,
                statement_index=statement_index,
            )
        )
        is not None
    ]
    if len(response) != len(raw_items):
        logger.warning(
            "Discarded malformed statement extraction candidates.",
            extra={
                "source_file": str(source_file),
                "candidate_count": len(raw_items),
                "admitted_candidate_count": len(response),
            },
        )
    normalized["response"] = response
    return cast(NormalizedExtractionPayload, normalized)


def as_normalized_extraction_payload(
    payload: Mapping[str, Any],
) -> NormalizedExtractionPayload:
    """Admit a raw fixture or file artifact as a normalized extraction payload."""

    if "raw_completion" in payload or "choices" in payload:
        raise ValueError("Raw provider completions are not cached extraction payloads")

    actual_keys = set(payload)
    if actual_keys != NORMALIZED_EXTRACTION_PAYLOAD_KEYS:
        raise ValueError(
            "Normalized extraction payload keys mismatch: "
            f"expected {sorted(NORMALIZED_EXTRACTION_PAYLOAD_KEYS)}, "
            f"got {sorted(actual_keys)}"
        )

    source_file = payload.get("source_file")
    if not isinstance(source_file, str):
        raise ValueError("Normalized extraction payload source_file is not a string")

    model = payload.get("model")
    if not isinstance(model, str):
        raise ValueError("Normalized extraction payload model is not a string")

    usage = payload.get("usage")
    if not isinstance(usage, dict):
        raise ValueError("Normalized extraction payload usage is not an object")

    finish_reason = payload.get("finish_reason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        raise ValueError(
            "Normalized extraction payload finish_reason is not string|null"
        )

    reasoning = payload.get("reasoning")
    if not isinstance(reasoning, list):
        raise ValueError("Normalized extraction payload reasoning is not a list")

    raw_response_chars = payload.get("raw_response_chars")
    if type(raw_response_chars) is not int:
        raise ValueError(
            "Normalized extraction payload raw_response_chars is not an integer"
        )

    raw_items = _normalize_response_data(payload.get("response"))
    response = [
        as_extracted_statement_payload(item, statement_index=statement_index)
        for statement_index, item in enumerate(raw_items)
    ]

    return cast(
        NormalizedExtractionPayload,
        {
            "source_file": source_file,
            "model": model,
            "usage": usage,
            "finish_reason": finish_reason,
            "reasoning": reasoning,
            "raw_response_chars": raw_response_chars,
            "response": response,
        },
    )


__all__ = [
    "EXTRACTION_STATEMENT_TYPES",
    "REFERENCE_KINDS",
    "as_normalized_extraction_payload",
    "as_extracted_statement_payload",
    "normalize_extraction_completion",
]
