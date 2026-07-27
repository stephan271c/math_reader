"""Sanitize resolver statement payloads into the app-owned index projection.

The pipeline may emit richer statement JSON than the app persists. This module
keeps only statement-index fields, validates app-visible identity and source
locations, and exposes immutable rows for repository ingestion.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
import hashlib
import math
from typing import Any, cast

from app.db.sanitization import strip_nul_chars
from app.documents.regions import (
    AppLineRegion,
    AppPdfRegion,
    line_regions_to_payload,
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
    pdf_regions_to_payload,
)
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.location_evidence import StatementLocationEvidence
from app.statement_index.names import (
    canonical_statement_label,
    canonical_statement_type,
    statement_display_name_from_parts,
)
from doc_processing.reconciliation.contracts import StatementTextOrigin
from doc_processing.reconciliation.statement_body_repair import (
    STATEMENT_BODY_REPAIR_VERSION,
)
from doc_processing.reconciliation.statement_linker import STATEMENT_LINKER_VERSION
from doc_processing.statement_location_contracts import (
    BOUNDARY_EVIDENCE_VALUES,
    STATEMENT_LOCATION_METHODS,
    STATEMENT_LOCATION_POLICY_ID,
    BoundaryEvidence,
    StatementLocationMethod,
    is_best_effort_highlight_eligible,
)
from doc_processing.text_spans import TextSpan


APP_STATEMENT_FIELDS = frozenset(
    {
        "index",
        "type",
        "author_label",
        "system_number",
        "statement",
        "statement_text_origin",
        "body_repair",
        "proof",
        "markdown_start_offset",
        "markdown_end_offset",
        "markdown_start_line",
        "markdown_end_line",
        "pdf_regions",
        "line_regions",
        "statement_location",
        "proof_markdown_start_offset",
        "proof_markdown_end_offset",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
        "proof_pdf_regions",
        "proof_line_regions",
        "proof_location",
        "equations",
        "references",
    }
)

_STATEMENT_TEXT_ORIGINS = frozenset({"llm", "ocr", "tex"})
_BODY_REPAIR_FIELDS = frozenset(
    {
        "schema_version",
        "action",
        "tex_row_id",
        "llm_row_id",
        "linker_version",
        "repair_version",
        "original_body",
        "final_ocr_body",
        "accepted_ocr_span",
    }
)


@dataclass(frozen=True, slots=True)
class StatementBodyRepairProvenance:
    """Exact audit data for one whole-body OCR replacement."""

    tex_row_id: str
    llm_row_id: str
    linker_version: str
    repair_version: str
    original_body: str
    final_ocr_body: str
    accepted_ocr_span: tuple[str, int, int]
    schema_version: int = 1

    def to_payload(self) -> dict[str, object]:
        span_id, start, end = self.accepted_ocr_span
        return {
            "schema_version": self.schema_version,
            "action": "replace_from_ocr",
            "tex_row_id": self.tex_row_id,
            "llm_row_id": self.llm_row_id,
            "linker_version": self.linker_version,
            "repair_version": self.repair_version,
            "original_body": self.original_body,
            "final_ocr_body": self.final_ocr_body,
            "accepted_ocr_span": {
                "span_id": span_id,
                "start_offset": start,
                "end_offset": end,
            },
        }


@dataclass(frozen=True, slots=True)
class AppStatementRow:
    """Validated app projection of one resolver statement payload."""

    statement_index: int
    statement_type: str
    author_label: str | None
    system_number: str
    statement_text: str
    statement_text_origin: StatementTextOrigin
    body_repair: StatementBodyRepairProvenance | None
    proof_text: str | None
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    pdf_regions: tuple[AppPdfRegion, ...]
    line_regions: tuple[AppLineRegion, ...]
    statement_location: StatementLocationEvidence | None
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None
    proof_pdf_regions: tuple[AppPdfRegion, ...]
    proof_line_regions: tuple[AppLineRegion, ...]
    proof_location: StatementLocationEvidence | None
    equations: tuple[str, ...] | None
    references: tuple[int, ...]
    _projection_fields: frozenset[str] = field(repr=False)


def strict_int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def ordered_unique_ints(values: Iterable[int]) -> list[int]:
    output: list[int] = []
    seen: set[int] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _reference_pointer_indices(raw_references: Any) -> list[int]:
    """Collapse resolver reference objects to ordered statement-index pointers."""

    if not isinstance(raw_references, list):
        raise StatementIndexContractError(
            f"Statement references must be a list when present; "
            f"got {type(raw_references).__name__}."
        )
    indices: list[int] = []
    for reference in raw_references:
        direct_index = strict_int_or_none(reference)
        if direct_index is not None:
            indices.append(direct_index)
            continue
        if not isinstance(reference, dict):
            continue
        resolved_index = strict_int_or_none(reference.get("resolved_index"))
        if resolved_index is None:
            continue
        indices.append(resolved_index)
    return ordered_unique_ints(indices)


def _required_statement_index(
    statement: dict[str, Any],
    *,
    statement_member_index: int,
) -> int:
    if "index" not in statement:
        raise StatementIndexContractError(
            f"Statement member {statement_member_index} is missing required index."
        )
    value = statement["index"]
    if strict_int_or_none(value) is None:
        raise StatementIndexContractError(
            f"Statement member {statement_member_index} index must be a strict "
            f"integer; got {type(value).__name__}."
        )
    return value


def _normalize_display_metadata(
    statement: dict[str, Any],
    *,
    statement_index: int,
) -> None:
    for field_name, normalizer in (
        ("type", canonical_statement_type),
        ("author_label", canonical_statement_label),
        ("system_number", canonical_statement_label),
    ):
        value = statement.get(field_name)
        if value is not None and not isinstance(value, str):
            raise StatementIndexContractError(
                f"Statement payload display field {field_name} must be a string "
                f"or None for statement_index={statement_index}; "
                f"got {type(value).__name__}."
            )
        if field_name in statement:
            statement[field_name] = normalizer(value)


def _validate_display_metadata(
    statement: dict[str, Any],
    *,
    statement_index: int,
) -> tuple[str, str]:
    statement_type = statement.get("type")
    author_label = statement.get("author_label")
    system_number = statement.get("system_number")
    if not isinstance(statement_type, str) or not statement_type:
        raise StatementIndexContractError(
            "Statement payload display metadata requires a non-empty statement type "
            f"for statement_index={statement_index}."
        )
    if not isinstance(system_number, str) or not system_number:
        raise StatementIndexContractError(
            "Statement payload display metadata requires a non-empty system number "
            f"for statement_index={statement_index}."
        )
    if (
        statement_display_name_from_parts(
            statement_type,
            author_label,
            system_number,
        )
        is None
    ):
        raise StatementIndexContractError(
            "Statement payload must include app-visible display metadata "
            f"for statement_index={statement_index}."
        )
    return statement_type, system_number


def _validate_statement_text(
    statement: dict[str, Any],
    *,
    statement_index: int,
) -> None:
    if "statement" not in statement:
        raise StatementIndexContractError(
            f"Statement payload is missing required statement text for "
            f"statement_index={statement_index}."
        )
    value = statement["statement"]
    if not isinstance(value, str) or not value.strip():
        raise StatementIndexContractError(
            "Statement payload statement must be a non-empty string for "
            f"statement_index={statement_index}; got {type(value).__name__}."
        )


def _statement_text_origin(
    statement: dict[str, Any],
    *,
    statement_index: int,
) -> StatementTextOrigin:
    value = statement.get("statement_text_origin", "llm")
    if not isinstance(value, str) or value not in _STATEMENT_TEXT_ORIGINS:
        raise StatementIndexContractError(
            "Statement payload statement_text_origin must be one of "
            f"{sorted(_STATEMENT_TEXT_ORIGINS)!r} for "
            f"statement_index={statement_index}; got {value!r}."
        )
    return cast(StatementTextOrigin, value)


def _body_repair_error(
    message: str, *, statement_index: int
) -> StatementIndexContractError:
    return StatementIndexContractError(
        f"Statement body repair {message} for statement_index={statement_index}."
    )


def _decode_statement_body_repair_payload(
    value: object,
    *,
    statement_index: int,
) -> StatementBodyRepairProvenance:
    if not isinstance(value, dict) or frozenset(value) != _BODY_REPAIR_FIELDS:
        raise _body_repair_error(
            "must use the exact version-1 field vocabulary",
            statement_index=statement_index,
        )
    schema_version = value.get("schema_version")
    if schema_version != 1 or isinstance(schema_version, bool):
        raise _body_repair_error(
            "schema_version must be the strict integer 1",
            statement_index=statement_index,
        )
    if value.get("action") != "replace_from_ocr":
        raise _body_repair_error(
            "action must be replace_from_ocr", statement_index=statement_index
        )
    strings: dict[str, str] = {}
    for name in (
        "tex_row_id",
        "llm_row_id",
        "linker_version",
        "repair_version",
        "original_body",
        "final_ocr_body",
    ):
        raw = value.get(name)
        if not isinstance(raw, str) or (
            name not in {"original_body", "final_ocr_body"} and not raw.strip()
        ):
            raise _body_repair_error(
                f"{name} must be valid text", statement_index=statement_index
            )
        strings[name] = raw
    if strings["original_body"] == strings["final_ocr_body"]:
        raise _body_repair_error(
            "must describe a changed whole body", statement_index=statement_index
        )
    span = value.get("accepted_ocr_span")
    if not isinstance(span, dict) or frozenset(span) != {
        "span_id",
        "start_offset",
        "end_offset",
    }:
        raise _body_repair_error(
            "must carry one exact accepted OCR span", statement_index=statement_index
        )
    span_id = span.get("span_id")
    start_offset = strict_int_or_none(span.get("start_offset"))
    end_offset = strict_int_or_none(span.get("end_offset"))
    if (
        not isinstance(span_id, str)
        or not span_id
        or start_offset is None
        or end_offset is None
        or start_offset < 0
        or start_offset >= end_offset
    ):
        raise _body_repair_error(
            "accepted OCR span is invalid", statement_index=statement_index
        )
    assert start_offset is not None
    assert end_offset is not None
    expected = hashlib.sha256(
        f"{start_offset}:{end_offset}:{strings['final_ocr_body']}".encode()
    ).hexdigest()
    if span_id != expected:
        raise _body_repair_error(
            "accepted OCR span identity is inconsistent",
            statement_index=statement_index,
        )
    return StatementBodyRepairProvenance(
        tex_row_id=strings["tex_row_id"],
        llm_row_id=strings["llm_row_id"],
        linker_version=strings["linker_version"],
        repair_version=strings["repair_version"],
        original_body=strings["original_body"],
        final_ocr_body=strings["final_ocr_body"],
        accepted_ocr_span=(span_id, start_offset, end_offset),
    )


def admit_statement_body_repair_payload(
    value: Any,
    *,
    final_statement_text: str,
    statement_text_origin: StatementTextOrigin,
    canonical_start_offset: int | None,
    canonical_end_offset: int | None,
    statement_index: int,
) -> StatementBodyRepairProvenance | None:
    """Admit the only durable production body-repair payload."""

    if value is None:
        return None
    if statement_text_origin != "ocr":
        raise _body_repair_error(
            "is only valid for OCR-origin text", statement_index=statement_index
        )
    provenance = _decode_statement_body_repair_payload(
        value, statement_index=statement_index
    )
    if provenance.linker_version != STATEMENT_LINKER_VERSION:
        raise _body_repair_error(
            "linker_version is not current", statement_index=statement_index
        )
    if provenance.repair_version != STATEMENT_BODY_REPAIR_VERSION:
        raise _body_repair_error(
            "repair_version is not current", statement_index=statement_index
        )
    if provenance.final_ocr_body != final_statement_text:
        raise _body_repair_error(
            "final body does not match statement text", statement_index=statement_index
        )
    if canonical_start_offset is None or canonical_end_offset is None:
        raise _body_repair_error(
            "requires canonical OCR offsets", statement_index=statement_index
        )
    _, provenance_start, provenance_end = provenance.accepted_ocr_span
    if (
        provenance_start != canonical_start_offset
        or provenance_end != canonical_end_offset
    ):
        raise _body_repair_error(
            "accepted OCR span must equal canonical statement offsets",
            statement_index=statement_index,
        )
    return provenance


def hydrate_statement_body_repair_from_canonical_payload(
    value: object,
) -> StatementBodyRepairProvenance | None:
    """Mechanically hydrate application-written version-1 repair JSON."""

    if value is None:
        return None
    payload = cast(dict[str, object], value)
    span = cast(dict[str, object], payload["accepted_ocr_span"])
    return StatementBodyRepairProvenance(
        tex_row_id=cast(str, payload["tex_row_id"]),
        llm_row_id=cast(str, payload["llm_row_id"]),
        linker_version=cast(str, payload["linker_version"]),
        repair_version=cast(str, payload["repair_version"]),
        original_body=cast(str, payload["original_body"]),
        final_ocr_body=cast(str, payload["final_ocr_body"]),
        accepted_ocr_span=(
            cast(str, span["span_id"]),
            cast(int, span["start_offset"]),
            cast(int, span["end_offset"]),
        ),
    )


def validate_statement_location_payload(
    value: Any,
    *,
    statement_index: int,
    field_name: str,
    canonical_offsets_present: bool | None = None,
) -> StatementLocationEvidence | None:
    """Decode compact evidence or narrow a historical pipeline audit envelope."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise StatementIndexContractError(
            f"Statement payload {field_name} must be an object or None for "
            f"statement_index={statement_index}."
        )
    compact_fields = {
        "schema_version",
        "policy_id",
        "estimated_span",
        "method",
        "boundary_evidence",
        "anomalies",
    }
    if set(value) == compact_fields:
        return StatementLocationEvidence.from_compact_payload(
            value,
            statement_index=statement_index,
            field_name=field_name,
        )
    expected_fields = {
        "schema_version",
        "policy_id",
        "normalization_profile_id",
        "located_span",
        "content_validation",
        "consumer_eligibility",
    }
    if set(value) != expected_fields:
        raise StatementIndexContractError(
            f"Statement payload {field_name} has an invalid field vocabulary for "
            f"statement_index={statement_index}."
        )
    audit_schema_version = value.get("schema_version")
    if audit_schema_version not in {
        "statement-location-audit-v1",
        "statement-location-audit-v2",
    }:
        raise StatementIndexContractError(
            f"Statement payload {field_name} has an unsupported schema version for "
            f"statement_index={statement_index}."
        )
    if (
        value.get("policy_id") != STATEMENT_LOCATION_POLICY_ID
        or value.get("normalization_profile_id") != "statement-offset-tokens-v1"
    ):
        raise StatementIndexContractError(
            f"Statement payload {field_name} has unsupported policy identifiers "
            f"for statement_index={statement_index}."
        )
    located_span = value.get("located_span")
    content_validation = value.get("content_validation")
    eligibility = value.get("consumer_eligibility")
    if not isinstance(located_span, dict) or not isinstance(content_validation, dict):
        raise StatementIndexContractError(
            f"Statement payload {field_name} requires location and content objects "
            f"for statement_index={statement_index}."
        )
    located_fields = {
        "alternatives",
        "anomalies",
        "candidate_truncated",
        "diagnostics",
        "end",
        "end_evidence",
        "location_method",
        "start",
        "start_evidence",
        "structural_bounds",
        "tie_count",
    }
    if set(located_span) != located_fields:
        raise StatementIndexContractError(
            f"Statement payload {field_name}.located_span has an invalid field "
            f"vocabulary for statement_index={statement_index}."
        )
    method = located_span.get("location_method")
    if method not in STATEMENT_LOCATION_METHODS:
        raise StatementIndexContractError(
            f"Statement payload {field_name} location method is invalid for "
            f"statement_index={statement_index}."
        )
    if (
        located_span.get("start_evidence") not in BOUNDARY_EVIDENCE_VALUES
        or located_span.get("end_evidence") not in BOUNDARY_EVIDENCE_VALUES
    ):
        raise StatementIndexContractError(
            f"Statement payload {field_name} boundary evidence is invalid for "
            f"statement_index={statement_index}."
        )
    if not isinstance(located_span.get("candidate_truncated"), bool):
        raise StatementIndexContractError(
            f"Statement payload {field_name} candidate_truncated must be boolean "
            f"for statement_index={statement_index}."
        )
    tie_count = strict_int_or_none(located_span.get("tie_count"))
    if tie_count is None or tie_count < 0:
        raise StatementIndexContractError(
            f"Statement payload {field_name} tie_count must be non-negative for "
            f"statement_index={statement_index}."
        )
    if not isinstance(eligibility, dict) or set(eligibility) != {
        "best_effort_highlight",
        "canonical_offsets",
    }:
        raise StatementIndexContractError(
            f"Statement payload {field_name}.consumer_eligibility is invalid for "
            f"statement_index={statement_index}."
        )
    if any(not isinstance(value, bool) for value in eligibility.values()):
        raise StatementIndexContractError(
            f"Statement payload {field_name} eligibility values must be booleans "
            f"for statement_index={statement_index}."
        )
    start = located_span.get("start")
    end = located_span.get("end")
    if (start is None) != (end is None):
        raise StatementIndexContractError(
            f"Statement payload {field_name} estimated offsets must both be present "
            f"or absent for statement_index={statement_index}."
        )
    if start is not None and (
        strict_int_or_none(start) is None
        or strict_int_or_none(end) is None
        or start < 0
        or start >= end
    ):
        raise StatementIndexContractError(
            f"Statement payload {field_name} estimated offsets must be an ordered "
            f"half-open span for statement_index={statement_index}."
        )
    if method == "unlocated" and start is not None:
        raise StatementIndexContractError(
            f"Statement payload {field_name} unlocated evidence cannot carry offsets "
            f"for statement_index={statement_index}."
        )
    if method != "unlocated" and start is None:
        raise StatementIndexContractError(
            f"Statement payload {field_name} located evidence requires offsets for "
            f"statement_index={statement_index}."
        )
    structural_bounds = located_span.get("structural_bounds")
    if structural_bounds is not None:
        if not isinstance(structural_bounds, dict) or set(structural_bounds) != {
            "start",
            "end",
        }:
            raise StatementIndexContractError(
                f"Statement payload {field_name} structural bounds are invalid for "
                f"statement_index={statement_index}."
            )
        bound_start = strict_int_or_none(structural_bounds.get("start"))
        bound_end = strict_int_or_none(structural_bounds.get("end"))
        if (
            bound_start is None
            or bound_end is None
            or bound_start < 0
            or bound_start > bound_end
            or (
                start is not None
                and (start < bound_start or end is None or end > bound_end)
            )
        ):
            raise StatementIndexContractError(
                f"Statement payload {field_name} structural bounds must contain the "
                f"located span for statement_index={statement_index}."
            )
    diagnostics = located_span.get("diagnostics")
    diagnostic_fields = {
        "edit_count",
        "matched_ordered_tokens",
        "missing_source_tokens",
        "source_token_count",
        "unexplained_markdown_tokens",
    }
    if not isinstance(diagnostics, dict) or set(diagnostics) != diagnostic_fields:
        raise StatementIndexContractError(
            f"Statement payload {field_name} diagnostics have an invalid field "
            f"vocabulary for statement_index={statement_index}."
        )
    if any(
        (item := strict_int_or_none(diagnostics.get(diagnostic))) is None or item < 0
        for diagnostic in diagnostic_fields
    ):
        raise StatementIndexContractError(
            f"Statement payload {field_name} diagnostics must be non-negative "
            f"integers for statement_index={statement_index}."
        )
    anomalies = located_span.get("anomalies")
    if (
        not isinstance(anomalies, list)
        or any(not isinstance(anomaly, str) or not anomaly for anomaly in anomalies)
        or len(set(anomalies)) != len(anomalies)
    ):
        raise StatementIndexContractError(
            f"Statement payload {field_name} anomalies must be unique non-empty "
            f"strings for statement_index={statement_index}."
        )
    alternatives = located_span.get("alternatives")
    historical_alternative_fields = frozenset(
        {
            "edit_count",
            "end",
            "matched_ordered_tokens",
            "method",
            "start",
        }
    )
    compact_alternative_fields = frozenset({"end", "method", "start"})
    if not isinstance(alternatives, list):
        raise StatementIndexContractError(
            f"Statement payload {field_name} alternatives must be a list for "
            f"statement_index={statement_index}."
        )
    for alternative in alternatives:
        if not isinstance(alternative, dict) or frozenset(alternative) not in {
            historical_alternative_fields,
            compact_alternative_fields,
        }:
            raise StatementIndexContractError(
                f"Statement payload {field_name} alternative vocabulary is invalid "
                f"for statement_index={statement_index}."
            )
        expected_alternative_fields = (
            historical_alternative_fields
            if audit_schema_version == "statement-location-audit-v1"
            else compact_alternative_fields
        )
        if frozenset(alternative) != expected_alternative_fields:
            raise StatementIndexContractError(
                f"Statement payload {field_name} alternative vocabulary disagrees "
                f"with its audit schema for statement_index={statement_index}."
            )
        alternative_start = strict_int_or_none(alternative.get("start"))
        alternative_end = strict_int_or_none(alternative.get("end"))
        if (
            alternative.get("method") not in STATEMENT_LOCATION_METHODS
            or alternative_start is None
            or alternative_end is None
            or alternative_start < 0
            or alternative_start >= alternative_end
        ):
            raise StatementIndexContractError(
                f"Statement payload {field_name} alternative evidence is invalid "
                f"for statement_index={statement_index}."
            )
        if set(alternative) == historical_alternative_fields:
            alternative_edits = strict_int_or_none(alternative.get("edit_count"))
            alternative_matches = strict_int_or_none(
                alternative.get("matched_ordered_tokens")
            )
            if (
                alternative_edits is None
                or alternative_edits < 0
                or alternative_matches is None
                or alternative_matches < 0
            ):
                raise StatementIndexContractError(
                    f"Statement payload {field_name} historical alternative "
                    f"diagnostics are invalid for statement_index={statement_index}."
                )
    content_fields = {
        "accepted",
        "candidate_precision",
        "character_similarity",
        "classification",
        "length_ratio",
        "reason",
        "source_recall",
        "strict_validation_kind",
    }
    if set(content_validation) != content_fields:
        raise StatementIndexContractError(
            f"Statement payload {field_name}.content_validation has an invalid field "
            f"vocabulary for statement_index={statement_index}."
        )
    classification = content_validation.get("classification")
    if classification not in {
        "exact",
        "normalized",
        "near_equivalent",
        "partial",
        "omitted",
        "over_wide",
        "mismatch",
    }:
        raise StatementIndexContractError(
            f"Statement payload {field_name} content classification is invalid for "
            f"statement_index={statement_index}."
        )
    accepted = content_validation.get("accepted")
    if not isinstance(accepted, bool) or accepted != (
        classification in {"exact", "normalized", "near_equivalent"}
    ):
        raise StatementIndexContractError(
            f"Statement payload {field_name} accepted flag disagrees with content "
            f"classification for statement_index={statement_index}."
        )
    if content_validation.get("strict_validation_kind") not in {
        "exact",
        "compact_whitespace",
        "fuzzy",
        "partial",
        "mismatch",
        "invalid_offsets",
    }:
        raise StatementIndexContractError(
            f"Statement payload {field_name} strict validation kind is invalid for "
            f"statement_index={statement_index}."
        )
    for ratio_field in (
        "candidate_precision",
        "character_similarity",
        "source_recall",
    ):
        ratio = content_validation.get(ratio_field)
        if ratio is not None and (
            isinstance(ratio, bool)
            or not isinstance(ratio, (int, float))
            or not math.isfinite(ratio)
            or not 0 <= ratio <= 1
        ):
            raise StatementIndexContractError(
                f"Statement payload {field_name}.{ratio_field} must be within [0,1] "
                f"for statement_index={statement_index}."
            )
    length_ratio = content_validation.get("length_ratio")
    if length_ratio is not None and (
        isinstance(length_ratio, bool)
        or not isinstance(length_ratio, (int, float))
        or not math.isfinite(length_ratio)
        or length_ratio < 0
    ):
        raise StatementIndexContractError(
            f"Statement payload {field_name}.length_ratio must be non-negative for "
            f"statement_index={statement_index}."
        )
    reason = content_validation.get("reason")
    if reason is not None and (not isinstance(reason, str) or not reason):
        raise StatementIndexContractError(
            f"Statement payload {field_name}.reason must be a non-empty string or "
            f"None for statement_index={statement_index}."
        )
    expected_best_effort = is_best_effort_highlight_eligible(
        span_present=start is not None,
        method=cast(StatementLocationMethod, method),
        anomalies=anomalies,
    )
    expected_canonical = (
        start is not None
        and method in {"exact_raw", "exact_normalized", "aligned_two_sided"}
        and accepted
    )
    if (
        eligibility["best_effort_highlight"] != expected_best_effort
        or eligibility["canonical_offsets"] != expected_canonical
    ):
        raise StatementIndexContractError(
            f"Statement payload {field_name} eligibility disagrees with its evidence "
            f"for statement_index={statement_index}."
        )
    if (
        canonical_offsets_present is not None
        and eligibility["canonical_offsets"] != canonical_offsets_present
    ):
        raise StatementIndexContractError(
            f"Statement payload {field_name} canonical eligibility must agree with "
            f"canonical offsets for statement_index={statement_index}."
        )
    estimated_span = (
        TextSpan(start, end) if start is not None and end is not None else None
    )
    return StatementLocationEvidence(
        estimated_span=estimated_span,
        method=cast(StatementLocationMethod, method),
        start_evidence=cast(BoundaryEvidence, located_span["start_evidence"]),
        end_evidence=cast(BoundaryEvidence, located_span["end_evidence"]),
        anomalies=tuple(cast(list[str], anomalies)),
    )


def _validate_optional_string_field(
    statement: dict[str, Any],
    field_name: str,
    *,
    statement_index: int,
) -> None:
    value = statement.get(field_name)
    if value is not None and not isinstance(value, str):
        raise StatementIndexContractError(
            f"Statement payload field {field_name} must be a string or None "
            f"for statement_index={statement_index}; got {type(value).__name__}."
        )


def _validate_optional_string_list_field(
    statement: dict[str, Any],
    field_name: str,
    *,
    statement_index: int,
) -> None:
    if field_name not in statement:
        return
    value = statement[field_name]
    if not isinstance(value, list):
        raise StatementIndexContractError(
            f"Statement payload field {field_name} must be a list when present "
            f"for statement_index={statement_index}; got {type(value).__name__}."
        )
    for member_index, item in enumerate(value):
        if not isinstance(item, str):
            raise StatementIndexContractError(
                f"Statement payload field {field_name}[{member_index}] must be "
                f"a string for statement_index={statement_index}; "
                f"got {type(item).__name__}."
            )


def _optional_int_field(
    statement: dict[str, Any],
    field_name: str,
    *,
    statement_index: int,
    allow_negative: bool = True,
    allow_none: bool = True,
) -> int | None:
    if field_name not in statement:
        return None
    value = statement[field_name]
    if value is None:
        if not allow_none:
            raise StatementIndexContractError(
                f"Statement payload offset span requires non-null {field_name} "
                f"for statement_index={statement_index}."
            )
        return None
    if strict_int_or_none(value) is None:
        raise StatementIndexContractError(
            f"Statement payload field {field_name} must be a strict integer "
            f"or None for statement_index={statement_index}; "
            f"got {type(value).__name__}."
        )
    if not allow_negative and value < 0:
        raise StatementIndexContractError(
            f"Statement payload field {field_name} must be non-negative "
            f"for statement_index={statement_index}; got {value}."
        )
    return value


def _validate_offset_span(
    statement: dict[str, Any],
    *,
    statement_index: int,
    start_field: str,
    end_field: str,
) -> None:
    start_present = start_field in statement
    end_present = end_field in statement
    if start_present != end_present:
        missing_field = end_field if start_present else start_field
        raise StatementIndexContractError(
            f"Statement payload offset span requires both {start_field} and "
            f"{end_field} for statement_index={statement_index}; "
            f"missing {missing_field}."
        )
    if not start_present and not end_present:
        return
    if statement[start_field] is None and statement[end_field] is None:
        return
    start = _optional_int_field(
        statement,
        start_field,
        statement_index=statement_index,
        allow_negative=False,
        allow_none=False,
    )
    end = _optional_int_field(
        statement,
        end_field,
        statement_index=statement_index,
        allow_negative=False,
        allow_none=False,
    )
    if start is None or end is None:
        raise StatementIndexContractError(
            f"Statement payload offset span requires non-null {start_field} and "
            f"{end_field} for statement_index={statement_index}."
        )
    if start >= end:
        raise StatementIndexContractError(
            f"Statement payload offset span {start_field}/{end_field} must be "
            f"a non-empty ordered span for statement_index={statement_index}; "
            f"got start={start}, end={end}."
        )


def _validate_line_span(
    statement: dict[str, Any],
    *,
    statement_index: int,
    start_field: str,
    end_field: str,
) -> None:
    start = _optional_int_field(
        statement,
        start_field,
        statement_index=statement_index,
    )
    end = _optional_int_field(
        statement,
        end_field,
        statement_index=statement_index,
    )
    if (start is None) != (end is None):
        raise StatementIndexContractError(
            f"Statement payload line span requires both {start_field} and "
            f"{end_field} or neither for statement_index={statement_index}."
        )
    if start is None:
        return
    assert end is not None
    if start < 1 or end < 1 or start > end:
        raise StatementIndexContractError(
            f"Statement payload line span {start_field}/{end_field} must be an "
            f"ordered one-based range for statement_index={statement_index}; "
            f"got start={start}, end={end}."
        )


def _validate_location_fields(
    statement: dict[str, Any],
    *,
    statement_index: int,
) -> None:
    _validate_line_span(
        statement,
        statement_index=statement_index,
        start_field="markdown_start_line",
        end_field="markdown_end_line",
    )
    _validate_line_span(
        statement,
        statement_index=statement_index,
        start_field="proof_markdown_start_line",
        end_field="proof_markdown_end_line",
    )
    _validate_offset_span(
        statement,
        statement_index=statement_index,
        start_field="markdown_start_offset",
        end_field="markdown_end_offset",
    )
    _validate_offset_span(
        statement,
        statement_index=statement_index,
        start_field="proof_markdown_start_offset",
        end_field="proof_markdown_end_offset",
    )


def _validate_preserved_fields(
    statement: dict[str, Any],
    *,
    statement_index: int,
) -> None:
    _validate_optional_string_field(
        statement,
        "proof",
        statement_index=statement_index,
    )
    _validate_optional_string_list_field(
        statement,
        "equations",
        statement_index=statement_index,
    )


def _sanitize_statement(
    statement: dict[str, Any],
    *,
    statement_member_index: int,
) -> AppStatementRow:
    # Project richer pipeline/resolver payloads to app-owned statement-index
    # fields; unsupported keys are intentionally ignored here, while required
    # supported keys and values are validated below.
    sanitized_statement = {
        key: value for key, value in statement.items() if key in APP_STATEMENT_FIELDS
    }
    statement_index = _required_statement_index(
        sanitized_statement,
        statement_member_index=statement_member_index,
    )
    # Bound external display components before any generic string sanitizer can
    # traverse an unsupported resolver suffix. The second normalization below
    # handles values that become blank after the established NUL removal.
    _normalize_display_metadata(sanitized_statement, statement_index=statement_index)
    sanitized_statement = cast(dict[str, Any], strip_nul_chars(sanitized_statement))
    _normalize_display_metadata(sanitized_statement, statement_index=statement_index)
    statement_type, system_number = _validate_display_metadata(
        sanitized_statement,
        statement_index=statement_index,
    )
    _validate_statement_text(sanitized_statement, statement_index=statement_index)
    _validate_location_fields(sanitized_statement, statement_index=statement_index)
    _validate_preserved_fields(sanitized_statement, statement_index=statement_index)
    statement_text_origin = _statement_text_origin(
        sanitized_statement,
        statement_index=statement_index,
    )
    body_repair = admit_statement_body_repair_payload(
        sanitized_statement.get("body_repair"),
        final_statement_text=cast(str, sanitized_statement["statement"]),
        statement_text_origin=statement_text_origin,
        canonical_start_offset=cast(
            int | None, sanitized_statement.get("markdown_start_offset")
        ),
        canonical_end_offset=cast(
            int | None, sanitized_statement.get("markdown_end_offset")
        ),
        statement_index=statement_index,
    )
    statement_location = validate_statement_location_payload(
        sanitized_statement.get("statement_location"),
        statement_index=statement_index,
        field_name="statement_location",
        canonical_offsets_present=(
            sanitized_statement.get("markdown_start_offset") is not None
        ),
    )
    proof_location = validate_statement_location_payload(
        sanitized_statement.get("proof_location"),
        statement_index=statement_index,
        field_name="proof_location",
        canonical_offsets_present=(
            sanitized_statement.get("proof_markdown_start_offset") is not None
        ),
    )
    projection_fields = frozenset(sanitized_statement)

    return AppStatementRow(
        statement_index=statement_index,
        statement_type=statement_type,
        author_label=cast(str | None, sanitized_statement.get("author_label")),
        system_number=system_number,
        statement_text=cast(str, sanitized_statement["statement"]),
        statement_text_origin=statement_text_origin,
        body_repair=body_repair,
        proof_text=cast(str | None, sanitized_statement.get("proof")),
        markdown_start_offset=cast(
            int | None, sanitized_statement.get("markdown_start_offset")
        ),
        markdown_end_offset=cast(
            int | None, sanitized_statement.get("markdown_end_offset")
        ),
        markdown_start_line=cast(
            int | None, sanitized_statement.get("markdown_start_line")
        ),
        markdown_end_line=cast(
            int | None, sanitized_statement.get("markdown_end_line")
        ),
        pdf_regions=(
            tuple(
                normalize_pdf_regions_for_app(
                    sanitized_statement["pdf_regions"],
                    field_name="pdf_regions",
                )
            )
            if "pdf_regions" in projection_fields
            else ()
        ),
        line_regions=(
            tuple(
                normalize_line_regions_for_app(
                    sanitized_statement["line_regions"],
                    field_name="line_regions",
                )
            )
            if "line_regions" in projection_fields
            else ()
        ),
        statement_location=statement_location,
        proof_markdown_start_offset=cast(
            int | None, sanitized_statement.get("proof_markdown_start_offset")
        ),
        proof_markdown_end_offset=cast(
            int | None, sanitized_statement.get("proof_markdown_end_offset")
        ),
        proof_markdown_start_line=cast(
            int | None, sanitized_statement.get("proof_markdown_start_line")
        ),
        proof_markdown_end_line=cast(
            int | None, sanitized_statement.get("proof_markdown_end_line")
        ),
        proof_pdf_regions=(
            tuple(
                normalize_pdf_regions_for_app(
                    sanitized_statement["proof_pdf_regions"],
                    field_name="proof_pdf_regions",
                )
            )
            if "proof_pdf_regions" in projection_fields
            else ()
        ),
        proof_line_regions=(
            tuple(
                normalize_line_regions_for_app(
                    sanitized_statement["proof_line_regions"],
                    field_name="proof_line_regions",
                )
            )
            if "proof_line_regions" in projection_fields
            else ()
        ),
        proof_location=proof_location,
        equations=(
            tuple(cast(list[str], sanitized_statement["equations"]))
            if "equations" in projection_fields
            else None
        ),
        references=(
            tuple(_reference_pointer_indices(sanitized_statement["references"]))
            if "references" in projection_fields
            else ()
        ),
        _projection_fields=projection_fields,
    )


def _sanitize_resolved_statements_for_app(payload: Any) -> tuple[AppStatementRow, ...]:
    """Validate raw resolver JSON into canonical app statement rows."""

    if not isinstance(payload, dict):
        raise StatementIndexContractError(
            "Resolved statements JSON must be a dictionary."
        )

    payload_dict = cast(dict[str, Any], payload)
    if "statements" not in payload_dict:
        raise StatementIndexContractError(
            "Resolved statements JSON must include a statements list."
        )
    statements = payload_dict["statements"]
    if not isinstance(statements, list):
        raise StatementIndexContractError(
            f"Resolved statements JSON statements must be a list; "
            f"got {type(statements).__name__}."
        )

    rows: list[AppStatementRow] = []
    seen_indexes: set[int] = set()
    for member_index, statement in enumerate(statements):
        if not isinstance(statement, dict):
            raise StatementIndexContractError(
                f"Statement member {member_index} must be a dictionary; "
                f"got {type(statement).__name__}."
            )
        row = _sanitize_statement(
            statement,
            statement_member_index=member_index,
        )
        if row.statement_index in seen_indexes:
            raise StatementIndexContractError(
                f"Duplicate statement index {row.statement_index} in resolved payload."
            )
        seen_indexes.add(row.statement_index)
        rows.append(row)

    return tuple(rows)


def _statement_row_to_projection(row: AppStatementRow) -> dict[str, Any]:
    """Serialize one admitted row without revalidating canonical values."""

    fields = row._projection_fields
    statement: dict[str, Any] = {
        "index": row.statement_index,
    }
    if "type" in fields:
        statement["type"] = row.statement_type
    if "author_label" in fields:
        statement["author_label"] = row.author_label
    if "system_number" in fields:
        statement["system_number"] = row.system_number
    statement["statement"] = row.statement_text
    if "statement_text_origin" in fields or row.statement_text_origin != "llm":
        statement["statement_text_origin"] = row.statement_text_origin
    if "body_repair" in fields:
        statement["body_repair"] = (
            row.body_repair.to_payload() if row.body_repair is not None else None
        )
    if "proof" in fields:
        statement["proof"] = row.proof_text
    if "markdown_start_offset" in fields:
        statement["markdown_start_offset"] = row.markdown_start_offset
    if "markdown_end_offset" in fields:
        statement["markdown_end_offset"] = row.markdown_end_offset
    if "markdown_start_line" in fields:
        statement["markdown_start_line"] = row.markdown_start_line
    if "markdown_end_line" in fields:
        statement["markdown_end_line"] = row.markdown_end_line
    if "pdf_regions" in fields:
        statement["pdf_regions"] = pdf_regions_to_payload(row.pdf_regions)
    if "line_regions" in fields:
        statement["line_regions"] = line_regions_to_payload(row.line_regions)
    if "statement_location" in fields:
        statement["statement_location"] = (
            row.statement_location.to_payload()
            if row.statement_location is not None
            else None
        )
    if "proof_markdown_start_offset" in fields:
        statement["proof_markdown_start_offset"] = row.proof_markdown_start_offset
    if "proof_markdown_end_offset" in fields:
        statement["proof_markdown_end_offset"] = row.proof_markdown_end_offset
    if "proof_markdown_start_line" in fields:
        statement["proof_markdown_start_line"] = row.proof_markdown_start_line
    if "proof_markdown_end_line" in fields:
        statement["proof_markdown_end_line"] = row.proof_markdown_end_line
    if "proof_pdf_regions" in fields:
        statement["proof_pdf_regions"] = pdf_regions_to_payload(row.proof_pdf_regions)
    if "proof_line_regions" in fields:
        statement["proof_line_regions"] = line_regions_to_payload(
            row.proof_line_regions
        )
    if "proof_location" in fields:
        statement["proof_location"] = (
            row.proof_location.to_payload() if row.proof_location is not None else None
        )
    if "equations" in fields:
        statement["equations"] = list(cast(tuple[str, ...], row.equations))
    if "references" in fields:
        statement["references"] = list(row.references)
    return statement


def _canonical_projection(
    rows: tuple[AppStatementRow, ...],
) -> dict[str, list[dict[str, Any]]]:
    return {"statements": [_statement_row_to_projection(row) for row in rows]}


@dataclass(frozen=True, slots=True, init=False)
class AppResolvedStatements:
    """Canonical admitted statement collection."""

    _statement_rows: tuple[AppStatementRow, ...]

    def __init__(self) -> None:
        raise TypeError(
            "Use AppResolvedStatements.from_pipeline_payload to create app "
            "resolved statement payloads."
        )

    @classmethod
    def from_pipeline_payload(cls, raw_payload: Any) -> AppResolvedStatements:
        """Create the app projection from raw pipeline/resolver JSON."""

        rows = _sanitize_resolved_statements_for_app(raw_payload)
        instance = object.__new__(cls)
        object.__setattr__(instance, "_statement_rows", rows)
        return instance

    def as_dict(self) -> dict[str, Any]:
        """Return a fresh compatibility export derived from canonical rows."""

        return _canonical_projection(self._statement_rows)

    def statement_rows(self) -> tuple[AppStatementRow, ...]:
        return self._statement_rows
