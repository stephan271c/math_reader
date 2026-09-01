"""Normalize provider candidates and validate checkpointed extraction payloads.

Provider candidate data is admitted best effort before statement identities are
assigned. Checkpointed payloads and fixtures remain strict pipeline-owned contracts.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
import logging
from pathlib import Path
from typing import Any, cast

from doc_processing.extraction.contracts import (
    ExtractedStatementPayload,
    NormalizedExtractionPayload,
)
from doc_processing.latex_utils.statements.types import STATEMENT_ENVIRONMENTS
from doc_processing.llm_io.payloads import (
    ParsedProviderJson,
    ProviderJsonParseFailure,
    ProviderJsonParseError,
    ProviderJsonProvenance,
    parse_provider_completion_json,
    parse_provider_completion_payload,
    parse_text_generation_json,
)
from doc_processing.llm_io.text_generation import TextGenerationResult
from doc_processing.llm_io.api_protocol import admit_api_protocol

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
_NORMALIZED_EXTRACTION_OPTIONAL_KEYS = {"api_protocol"}

logger = logging.getLogger(__name__)


class ExtractionOutputFailureReason(StrEnum):
    """Stable contract-failure classifications for one provider output."""

    NO_CONTENT = "no_content"
    MALFORMED_JSON = "malformed_json"
    INCOMPLETE_FINISH_REASON = "incomplete_finish_reason"
    UNSUPPORTED_TOP_LEVEL = "unsupported_top_level"
    UNSUPPORTED_RESPONSE_ENVELOPE = "unsupported_response_envelope"
    INVALID_CANDIDATES = "invalid_candidates"


class ExtractionOutputContractError(ValueError):
    """A paid completion cannot become a checkpointable statement chunk payload."""

    def __init__(
        self,
        message: str,
        *,
        reason: ExtractionOutputFailureReason,
        finish_reason: str | None = None,
        raw_response_chars: int | None = None,
        parse_provenance: ProviderJsonProvenance | None = None,
        parsed_top_level_type: str | None = None,
        raw_candidate_count: int | None = None,
        admitted_candidate_count: int | None = None,
        repaired_optional_candidate_count: int | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.finish_reason = finish_reason
        self.raw_response_chars = raw_response_chars
        self.parse_provenance = parse_provenance
        self.parsed_top_level_type = parsed_top_level_type
        self.raw_candidate_count = raw_candidate_count
        self.admitted_candidate_count = admitted_candidate_count
        self.repaired_optional_candidate_count = repaired_optional_candidate_count


@dataclass(frozen=True, slots=True)
class NormalizedExtractionAttempt:
    """One output attempt admitted as a complete checkpointable chunk payload."""

    payload: NormalizedExtractionPayload
    parse_provenance: ProviderJsonProvenance
    parsed_top_level_type: str
    raw_candidate_count: int
    admitted_candidate_count: int
    repaired_optional_candidate_count: int


_SUCCESS_FINISH_REASONS = frozenset({"completed", "end_turn", "stop"})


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
    *,
    parsed_json: ParsedProviderJson,
) -> dict[str, Any]:
    normalized = parse_provider_completion_payload(
        completion,
        parsed_json=parsed_json,
    )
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


def _candidate_counts(value: Any) -> tuple[int | None, int | None]:
    if isinstance(value, dict) and set(value) == {"response"}:
        response = value.get("response")
        if isinstance(response, list):
            return _candidate_counts(response)
    if isinstance(value, list):
        admitted = sum(
            _admit_provider_statement(item, statement_index=index) is not None
            for index, item in enumerate(value)
        )
        return len(value), admitted
    if isinstance(value, dict):
        admitted = _admit_provider_statement(value, statement_index=0)
        return 1, int(admitted is not None)
    return None, None


def _optional_fields_were_repaired(
    raw_item: Any,
    admitted_item: ExtractedStatementPayload,
) -> bool:
    if not isinstance(raw_item, dict):
        return False
    optional_fields = (
        "author_label",
        "system_number",
        "proof",
        "equations",
        "references",
    )
    canonical_fields = {
        "type",
        "author_label",
        "system_number",
        "inferred",
        "statement",
        "proof",
        "equations",
        "references",
    }
    return bool(set(raw_item) - canonical_fields) or any(
        field_name not in raw_item
        or raw_item.get(field_name) != admitted_item[field_name]
        for field_name in optional_fields
    )


def _output_contract_error(
    message: str,
    *,
    reason: ExtractionOutputFailureReason,
    parsed_json: ParsedProviderJson | None = None,
    finish_reason: str | None = None,
    raw_candidate_count: int | None = None,
    admitted_candidate_count: int | None = None,
    repaired_optional_candidate_count: int | None = None,
    raw_response_chars: int | None = None,
) -> ExtractionOutputContractError:
    return ExtractionOutputContractError(
        message,
        reason=reason,
        finish_reason=finish_reason,
        raw_response_chars=(
            parsed_json.raw_response_chars
            if parsed_json is not None
            else raw_response_chars
        ),
        parse_provenance=(parsed_json.provenance if parsed_json is not None else None),
        parsed_top_level_type=(
            parsed_json.top_level_type if parsed_json is not None else None
        ),
        raw_candidate_count=raw_candidate_count,
        admitted_candidate_count=admitted_candidate_count,
        repaired_optional_candidate_count=repaired_optional_candidate_count,
    )


def _completion_finish_reason(completion: dict[str, Any]) -> str | None:
    choices = completion.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    finish_reason = choices[0].get("finish_reason")
    return finish_reason if isinstance(finish_reason, str) else None


def classify_extraction_completion(
    source_file: Path,
    completion: dict[str, Any] | TextGenerationResult,
) -> NormalizedExtractionAttempt:
    """Classify one complete provider message as checkpointable output."""

    finish_reason = (
        completion.finish_reason
        if isinstance(completion, TextGenerationResult)
        else _completion_finish_reason(completion)
    )
    try:
        parsed_json = (
            parse_text_generation_json(completion.text)
            if isinstance(completion, TextGenerationResult)
            else parse_provider_completion_json(completion)
        )
    except ProviderJsonParseError as exc:
        reason = (
            ExtractionOutputFailureReason.NO_CONTENT
            if exc.reason is ProviderJsonParseFailure.NO_CONTENT
            else ExtractionOutputFailureReason.MALFORMED_JSON
        )
        raise _output_contract_error(
            str(exc),
            reason=reason,
            finish_reason=finish_reason,
            raw_response_chars=exc.raw_response_chars,
        ) from exc

    if isinstance(completion, TextGenerationResult):
        normalized = {
            "source_file": str(source_file),
            "model": completion.model,
            "api_protocol": completion.api_protocol,
            "usage": completion.usage,
            "finish_reason": completion.finish_reason,
            "reasoning": completion.reasoning,
            "raw_response_chars": parsed_json.raw_response_chars,
            "response": parsed_json.value,
        }
    else:
        normalized = _normalized_payload_from_completion(
            source_file,
            completion,
            parsed_json=parsed_json,
        )
    finish_reason = normalized.get("finish_reason")
    raw_candidate_count, admitted_candidate_count = _candidate_counts(parsed_json.value)

    if parsed_json.provenance in {
        ProviderJsonProvenance.INNER_CANDIDATE,
        ProviderJsonProvenance.REPAIRED_FENCE,
        ProviderJsonProvenance.REPAIRED_RESPONSE,
    }:
        raise _output_contract_error(
            "Statement extraction response was not one complete valid JSON document",
            reason=ExtractionOutputFailureReason.MALFORMED_JSON,
            parsed_json=parsed_json,
            finish_reason=finish_reason,
            raw_candidate_count=raw_candidate_count,
            admitted_candidate_count=admitted_candidate_count,
        )

    parsed_value = parsed_json.value
    bare_singleton = False
    if isinstance(parsed_value, list):
        raw_items = parsed_value
    elif isinstance(parsed_value, dict):
        if set(parsed_value) == {"response"} and isinstance(
            parsed_value.get("response"), list
        ):
            raw_items = parsed_value["response"]
        else:
            admitted_singleton = _admit_provider_statement(
                parsed_value,
                statement_index=0,
            )
            if admitted_singleton is None:
                raise _output_contract_error(
                    "Statement extraction returned an unsupported response object",
                    reason=ExtractionOutputFailureReason.UNSUPPORTED_RESPONSE_ENVELOPE,
                    parsed_json=parsed_json,
                    finish_reason=finish_reason,
                    raw_candidate_count=1,
                    admitted_candidate_count=0,
                )
            bare_singleton = True
            raw_items = [parsed_value]
    else:
        raise _output_contract_error(
            "Statement extraction returned an unsupported top-level JSON value",
            reason=ExtractionOutputFailureReason.UNSUPPORTED_TOP_LEVEL,
            parsed_json=parsed_json,
            finish_reason=finish_reason,
        )

    response: list[ExtractedStatementPayload | None] = []
    repaired_optional_candidate_count = 0
    for statement_index, item in enumerate(raw_items):
        admitted_item = _admit_provider_statement(
            item,
            statement_index=statement_index,
        )
        response.append(admitted_item)
        if admitted_item is not None and _optional_fields_were_repaired(
            item,
            admitted_item,
        ):
            repaired_optional_candidate_count += 1
    admitted_items = [item for item in response if item is not None]
    raw_candidate_count = len(raw_items)
    admitted_candidate_count = len(admitted_items)

    finish_reason_token = (
        finish_reason.strip().casefold()
        if isinstance(finish_reason, str) and finish_reason.strip()
        else None
    )
    if (
        finish_reason_token is not None
        and finish_reason_token not in _SUCCESS_FINISH_REASONS
    ):
        raise _output_contract_error(
            "Statement extraction generation did not finish successfully",
            reason=ExtractionOutputFailureReason.INCOMPLETE_FINISH_REASON,
            parsed_json=parsed_json,
            finish_reason=finish_reason,
            raw_candidate_count=raw_candidate_count,
            admitted_candidate_count=admitted_candidate_count,
            repaired_optional_candidate_count=repaired_optional_candidate_count,
        )

    if bare_singleton:
        raise _output_contract_error(
            "Statement extraction requires a top-level JSON array",
            reason=ExtractionOutputFailureReason.UNSUPPORTED_TOP_LEVEL,
            parsed_json=parsed_json,
            finish_reason=finish_reason,
            raw_candidate_count=1,
            admitted_candidate_count=1,
            repaired_optional_candidate_count=repaired_optional_candidate_count,
        )

    if admitted_candidate_count != raw_candidate_count:
        logger.warning(
            "Rejected statement extraction output with malformed required fields.",
            extra={
                "source_file": str(source_file),
                "candidate_count": raw_candidate_count,
                "admitted_candidate_count": admitted_candidate_count,
            },
        )
        raise _output_contract_error(
            "Statement extraction candidates violate required statement fields",
            reason=ExtractionOutputFailureReason.INVALID_CANDIDATES,
            parsed_json=parsed_json,
            finish_reason=finish_reason,
            raw_candidate_count=raw_candidate_count,
            admitted_candidate_count=admitted_candidate_count,
            repaired_optional_candidate_count=repaired_optional_candidate_count,
        )

    if repaired_optional_candidate_count:
        logger.warning(
            "Normalized optional statement extraction fields.",
            extra={
                "source_file": str(source_file),
                "candidate_count": raw_candidate_count,
                "repaired_optional_candidate_count": (
                    repaired_optional_candidate_count
                ),
            },
        )

    normalized["response"] = admitted_items
    payload = cast(NormalizedExtractionPayload, normalized)
    return NormalizedExtractionAttempt(
        payload=payload,
        parse_provenance=parsed_json.provenance,
        parsed_top_level_type=parsed_json.top_level_type,
        raw_candidate_count=raw_candidate_count,
        admitted_candidate_count=admitted_candidate_count,
        repaired_optional_candidate_count=repaired_optional_candidate_count,
    )


def normalize_extraction_completion(
    source_file: Path,
    completion: dict[str, Any] | TextGenerationResult,
) -> NormalizedExtractionPayload:
    """Convert one complete generated result into a checkpointable chunk payload."""

    return classify_extraction_completion(source_file, completion).payload


def as_normalized_extraction_payload(
    payload: Mapping[str, Any],
) -> NormalizedExtractionPayload:
    """Admit a raw fixture or file artifact as a normalized extraction payload."""

    if "raw_completion" in payload or "choices" in payload:
        raise ValueError(
            "Raw provider completions are not checkpointed extraction payloads"
        )

    actual_keys = set(payload)
    if actual_keys not in {
        frozenset(NORMALIZED_EXTRACTION_PAYLOAD_KEYS),
        frozenset(
            NORMALIZED_EXTRACTION_PAYLOAD_KEYS | _NORMALIZED_EXTRACTION_OPTIONAL_KEYS
        ),
    }:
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

    api_protocol = (
        admit_api_protocol(payload["api_protocol"])
        if "api_protocol" in payload
        else None
    )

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

    normalized: dict[str, object] = {
        "source_file": source_file,
        "model": model,
        "usage": usage,
        "finish_reason": finish_reason,
        "reasoning": reasoning,
        "raw_response_chars": raw_response_chars,
        "response": response,
    }
    if api_protocol is not None:
        normalized["api_protocol"] = api_protocol
    return cast(NormalizedExtractionPayload, normalized)


__all__ = [
    "EXTRACTION_STATEMENT_TYPES",
    "ExtractionOutputContractError",
    "ExtractionOutputFailureReason",
    "NormalizedExtractionAttempt",
    "REFERENCE_KINDS",
    "as_normalized_extraction_payload",
    "as_extracted_statement_payload",
    "classify_extraction_completion",
    "normalize_extraction_completion",
]
