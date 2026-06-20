from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NotRequired, TypedDict, cast

from doc_processing.layout.layout_region_types import LineRegion, PdfRegion
from doc_processing.layout.region_payloads import (
    line_region_list_from_payload,
    pdf_region_list_from_payload,
)
from doc_processing.references.structured_payloads import (
    has_meaningful_structured_reference_field,
    validate_structured_reference_fields,
)


class UsedByReferencePayload(TypedDict, total=False):
    raw: str
    kind: str
    resolved_type: str
    resolution_method: str
    resolution_confidence: str


class UsedByStatementPayload(TypedDict):
    statement_index: int
    references: list[UsedByReferencePayload]


class ResolverCandidateResolutionPayload(TypedDict, total=False):
    index: int
    type: str | None
    labels: list[str]
    index_distance: int
    locality_field: str
    locality_distance: int
    locality_distance_units: float
    self_link: bool
    label_match_target: bool
    label_match_raw: bool
    typed_suffix_match: bool
    score: float
    requested_label: str


class ResolverEquationLinkPayload(TypedDict, total=False):
    status: str
    equation_labels: list[str]
    search_mode: str
    statement_anchor_bboxes: list[dict[str, Any]]
    equation_bbox_matches: list[dict[str, Any]]
    linked_statement_indices: list[int]
    linked_bbox_refs: list[dict[str, Any]]


class ResolverReferencePayload(TypedDict, total=False):
    """Structured reference fields accepted by the shared resolver boundary."""

    raw: str
    kind: str
    citation: str | None
    target: str | None
    source_field: str
    group_member_raw: str
    grouped_atomic: bool
    derived_from_raw: bool
    derived_citation_item: str
    _command: str
    _confidence_tier: str
    _parsed_label: str
    _parsed_type: str
    _ref_label: str
    _textual_absolute: bool
    _citation_item: str
    _citation_items: list[str]
    _equation_labels: list[str]
    parsed_statement_number: str
    parsed_statement_type: str
    citation_items: list[str]
    citation_locator: str
    citation_reference: bool
    citation_statement_name: str
    citation_statement_number: str
    citation_statement_type: str
    equation_labels: list[str]
    equation_reference: bool
    resolved_index: int | None
    resolved_indices: list[int]
    resolved_type: str | None
    resolution_method: str
    resolution_confidence: str
    resolution_status: str
    analysis_status: str
    candidate_resolutions: list[ResolverCandidateResolutionPayload]
    sub_locator: str
    equation_link: ResolverEquationLinkPayload
    target_collection: str | None
    target_index: int | None
    orphaned: bool
    orphan_reason: str
    comparison_identities: list[dict[str, Any]]


class ReferenceResolverStatementPayload(TypedDict, total=False):
    """Statement payload shape owned by the shared reference resolver."""

    type: str
    author_label: str | None
    system_number: str | None
    inferred: bool
    statement: str
    proof: str | None
    equations: list[str]
    references: list[ResolverReferencePayload]
    index: int
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    pdf_regions: list[PdfRegion]
    line_regions: list[LineRegion]
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None
    proof_pdf_regions: list[PdfRegion]
    proof_line_regions: list[LineRegion]
    used_by: list[UsedByStatementPayload]


class InternalReferenceResolverStatementPayload(TypedDict):
    """Validated resolver-internal statement shape."""

    type: str
    author_label: str | None
    system_number: str | None
    inferred: bool
    statement: str
    proof: str | None
    equations: list[str]
    references: list[ResolverReferencePayload]
    index: int
    markdown_start_offset: NotRequired[int | None]
    markdown_end_offset: NotRequired[int | None]
    markdown_start_line: NotRequired[int | None]
    markdown_end_line: NotRequired[int | None]
    pdf_regions: NotRequired[list[PdfRegion]]
    line_regions: NotRequired[list[LineRegion]]
    proof_markdown_start_offset: NotRequired[int | None]
    proof_markdown_end_offset: NotRequired[int | None]
    proof_markdown_start_line: NotRequired[int | None]
    proof_markdown_end_line: NotRequired[int | None]
    proof_pdf_regions: NotRequired[list[PdfRegion]]
    proof_line_regions: NotRequired[list[LineRegion]]
    used_by: NotRequired[list[UsedByStatementPayload]]


RESOLVER_STATEMENT_FIELDS = frozenset(
    {
        "type",
        "author_label",
        "system_number",
        "inferred",
        "statement",
        "proof",
        "equations",
        "references",
        "index",
        "markdown_start_offset",
        "markdown_end_offset",
        "markdown_start_line",
        "markdown_end_line",
        "pdf_regions",
        "line_regions",
        "proof_markdown_start_offset",
        "proof_markdown_end_offset",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
        "proof_pdf_regions",
        "proof_line_regions",
    }
)

_OPTIONAL_INTERNAL_RESOLVER_FIELDS = RESOLVER_STATEMENT_FIELDS - {
    "type",
    "author_label",
    "system_number",
    "inferred",
    "statement",
    "proof",
    "equations",
    "references",
    "index",
}


def _missing_required_field(position: int, field_name: str) -> ValueError:
    if field_name == "index":
        return ValueError(
            f"resolver statement at position {position} is missing integer index"
        )
    return ValueError(
        f"resolver statement at position {position} is missing required "
        f"field {field_name!r}"
    )


def _required_field(
    statement: ReferenceResolverStatementPayload,
    *,
    position: int,
    field_name: str,
) -> object:
    if field_name not in statement:
        raise _missing_required_field(position, field_name)
    return statement[field_name]


def _required_str(
    statement: ReferenceResolverStatementPayload,
    *,
    position: int,
    field_name: str,
) -> str:
    value = _required_field(statement, position=position, field_name=field_name)
    if not isinstance(value, str):
        raise ValueError(
            f"resolver statement at position {position} field {field_name!r} "
            "must be a string"
        )
    return value


def _required_optional_str(
    statement: ReferenceResolverStatementPayload,
    *,
    position: int,
    field_name: str,
) -> str | None:
    value = _required_field(statement, position=position, field_name=field_name)
    if value is not None and not isinstance(value, str):
        raise ValueError(
            f"resolver statement at position {position} field {field_name!r} "
            "must be a string or null"
        )
    return value


def _required_bool(
    statement: ReferenceResolverStatementPayload,
    *,
    position: int,
    field_name: str,
) -> bool:
    value = _required_field(statement, position=position, field_name=field_name)
    if not isinstance(value, bool):
        raise ValueError(
            f"resolver statement at position {position} field {field_name!r} "
            "must be a boolean"
        )
    return value


def _required_int_index(
    statement: ReferenceResolverStatementPayload,
    *,
    position: int,
) -> int:
    value = statement.get("index")
    if not isinstance(value, int) or isinstance(value, bool):
        raise _missing_required_field(position, "index")
    return value


def _required_str_list(
    statement: ReferenceResolverStatementPayload,
    *,
    position: int,
    field_name: str,
) -> list[str]:
    value = _required_field(statement, position=position, field_name=field_name)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(
            f"resolver statement at position {position} field {field_name!r} "
            "must be a list of strings"
        )
    return value


def _reference_context(position: int, reference_index: int) -> str:
    return f"resolver statement at position {position} reference {reference_index}"


def _validate_resolver_reference_payload(
    reference: Mapping[str, Any],
    *,
    position: int,
    reference_index: int,
) -> ResolverReferencePayload:
    context = _reference_context(position, reference_index)
    if not has_meaningful_structured_reference_field(reference):
        raise ValueError(f"{context} must contain a supported reference identity field")

    return cast(
        ResolverReferencePayload,
        validate_structured_reference_fields(
            reference, context=context, mode="resolver"
        ),
    )


def required_resolver_reference_list(
    statement: Mapping[str, Any],
    *,
    position: int,
) -> list[ResolverReferencePayload]:
    if "references" not in statement:
        raise _missing_required_field(position, "references")
    value = statement["references"]
    if not isinstance(value, list):
        raise ValueError(
            f"resolver statement at position {position} field 'references' "
            "must be a list"
        )
    references: list[ResolverReferencePayload] = []
    for reference_index, reference in enumerate(value):
        if not isinstance(reference, Mapping):
            raise ValueError(
                f"resolver statement at position {position} reference "
                f"{reference_index} is not an object"
            )
        references.append(
            _validate_resolver_reference_payload(
                reference,
                position=position,
                reference_index=reference_index,
            )
        )
    return references


def _validate_internal_reference_resolver_statement(
    statement: ReferenceResolverStatementPayload,
    *,
    position: int,
) -> InternalReferenceResolverStatementPayload:
    resolver_statement: dict[str, Any] = {
        "type": _required_str(statement, position=position, field_name="type"),
        "author_label": _required_optional_str(
            statement,
            position=position,
            field_name="author_label",
        ),
        "system_number": _required_optional_str(
            statement,
            position=position,
            field_name="system_number",
        ),
        "inferred": _required_bool(
            statement,
            position=position,
            field_name="inferred",
        ),
        "statement": _required_str(
            statement,
            position=position,
            field_name="statement",
        ),
        "proof": _required_optional_str(
            statement,
            position=position,
            field_name="proof",
        ),
        "equations": _required_str_list(
            statement,
            position=position,
            field_name="equations",
        ),
        "references": required_resolver_reference_list(
            statement,
            position=position,
        ),
        "index": _required_int_index(statement, position=position),
    }
    for key in _OPTIONAL_INTERNAL_RESOLVER_FIELDS:
        if key in statement:
            resolver_statement[key] = statement[key]
    return cast(InternalReferenceResolverStatementPayload, resolver_statement)


def build_reference_resolver_statements(
    statements: Sequence[Mapping[str, Any]],
) -> list[ReferenceResolverStatementPayload]:
    """Project inputs into the statement payload shape owned by the resolver."""
    resolver_statements: list[ReferenceResolverStatementPayload] = []
    for statement in statements:
        resolver_statement: ReferenceResolverStatementPayload = {}
        for key, value in statement.items():
            if key not in RESOLVER_STATEMENT_FIELDS:
                continue
            if key in {"pdf_regions", "proof_pdf_regions"}:
                resolver_statement[key] = pdf_region_list_from_payload(
                    value,
                    field_name=key,
                    context="reference resolver statement",
                )
                continue
            if key in {"line_regions", "proof_line_regions"}:
                resolver_statement[key] = line_region_list_from_payload(
                    value,
                    field_name=key,
                    context="reference resolver statement",
                )
                continue
            resolver_statement[key] = value
        resolver_statements.append(resolver_statement)
    return resolver_statements


def build_internal_reference_resolver_statements(
    statements: Sequence[Mapping[str, Any]],
) -> list[InternalReferenceResolverStatementPayload]:
    """Project and validate inputs for resolver-internal processing."""
    projected_statements = build_reference_resolver_statements(statements)
    return [
        _validate_internal_reference_resolver_statement(
            statement,
            position=position,
        )
        for position, statement in enumerate(projected_statements)
    ]


__all__ = [
    "InternalReferenceResolverStatementPayload",
    "ReferenceResolverStatementPayload",
    "RESOLVER_STATEMENT_FIELDS",
    "ResolverReferencePayload",
    "UsedByReferencePayload",
    "UsedByStatementPayload",
    "build_internal_reference_resolver_statements",
    "build_reference_resolver_statements",
    "required_resolver_reference_list",
]
