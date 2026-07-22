"""Validate the statement/reference payloads exchanged with resolution code.

This module owns the resolver-facing shape after extraction has flattened a
document. It projects statement fields to the resolver contract while preserving
reference provenance/extension fields after validating supported identities.
Malformed reference identities fail loudly instead of being repaired.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NotRequired, TypedDict, cast

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical as normalize_reference_label,
    normalize_type,
)
from doc_processing.layout.layout_region_types import LineRegion, PdfRegion
from doc_processing.layout.region_payloads import (
    line_region_list_from_payload,
    pdf_region_list_from_payload,
)


class UsedByReferencePayload(TypedDict, total=False):
    raw: str
    kind: str
    resolved_type: str
    resolution_method: str
    resolution_confidence: str
    resolved_author_label: str
    resolved_system_number: str


class UsedByStatementPayload(TypedDict):
    statement_index: int
    references: list[UsedByReferencePayload]


ResolverReferencePayload = dict[str, Any]


@dataclass(frozen=True, slots=True)
class ResolverSemanticLocatorComponents:
    statement_type: str
    locator: str


RESOLVER_REFERENCE_KINDS = frozenset(
    {"absolute", "relative", "semantic", "candidate", "unresolved"}
)
_RESOLVER_REFERENCE_STRING_FIELDS = frozenset(
    {
        "raw",
        "kind",
        "citation_statement_type",
        "citation_statement_number",
        "citation_locator",
    }
)
_RESOLVER_REFERENCE_OPTIONAL_STRING_FIELDS = frozenset(
    {
        "citation",
        "target",
        "resolved_type",
        "resolved_author_label",
        "resolved_system_number",
    }
)
_RESOLVER_REFERENCE_INT_FIELDS = frozenset({"resolved_index"})
_RESOLVER_REFERENCE_INT_LIST_FIELDS = frozenset({"resolved_indices"})
_RESOLVER_REFERENCE_STRING_LIST_FIELDS = frozenset(
    {"citation_items", "equation_labels"}
)


class ReferenceResolverStatementPayload(TypedDict, total=False):
    """Projected statement shape accepted at the resolver boundary."""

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
    """Validated resolver-internal statement shape with required core fields."""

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


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_resolver_reference_scalar_fields(
    reference: Mapping[str, Any],
    *,
    context: str,
) -> None:
    for field_name in _RESOLVER_REFERENCE_STRING_FIELDS:
        if field_name not in reference:
            continue
        value = reference[field_name]
        if not isinstance(value, str):
            raise ValueError(f"{context} field {field_name!r} must be a string")
        if field_name == "raw" and not value.strip():
            raise ValueError(
                f"{context} field {field_name!r} must be a non-empty string"
            )

    for field_name in _RESOLVER_REFERENCE_OPTIONAL_STRING_FIELDS:
        if field_name not in reference:
            continue
        value = reference[field_name]
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{context} field {field_name!r} must be string|null")

    for field_name in _RESOLVER_REFERENCE_INT_FIELDS:
        if field_name not in reference:
            continue
        value = reference[field_name]
        if value is not None and not _is_strict_int(value):
            raise ValueError(f"{context} field {field_name!r} must be integer|null")


def _validate_resolver_reference_list_fields(
    reference: Mapping[str, Any],
    *,
    context: str,
) -> None:
    for field_name in _RESOLVER_REFERENCE_STRING_LIST_FIELDS:
        if field_name not in reference:
            continue
        value = reference[field_name]
        if not isinstance(value, list) or not all(
            isinstance(item, str) and item.strip() for item in value
        ):
            raise ValueError(
                f"{context} field {field_name!r} must be a list of non-empty strings"
            )

    for field_name in _RESOLVER_REFERENCE_INT_LIST_FIELDS:
        if field_name not in reference:
            continue
        value = reference[field_name]
        if not isinstance(value, list) or not all(
            _is_strict_int(item) for item in value
        ):
            raise ValueError(
                f"{context} field {field_name!r} must be a list of integers"
            )


def _has_resolver_reference_scalar_identity(reference: Mapping[str, Any]) -> bool:
    for field_name in (
        "raw",
        "citation",
        "target",
    ):
        value = reference.get(field_name)
        if isinstance(value, str) and value.strip():
            return True
    return False


def resolver_semantic_locator_components_from_payload(
    reference: Mapping[str, Any],
) -> ResolverSemanticLocatorComponents | None:
    """Return normalized semantic citation identity when the payload is complete."""
    if reference.get("kind") != "semantic":
        return None

    statement_type = normalize_type(reference.get("citation_statement_type"))
    locator = normalize_reference_label(
        reference.get("citation_statement_number") or reference.get("citation_locator")
    )
    if not statement_type or not locator:
        return None
    return ResolverSemanticLocatorComponents(
        statement_type=statement_type,
        locator=locator,
    )


def _has_equation_reference_payload(reference: Mapping[str, Any]) -> bool:
    if reference.get("kind") != "absolute":
        return False
    if reference.get("equation_reference") is not True:
        return False

    equation_labels = reference.get("equation_labels")
    return isinstance(equation_labels, list) and len(equation_labels) > 0


def _has_meaningful_resolver_reference_field(reference: Mapping[str, Any]) -> bool:
    """Require an identity source that a later traversal stage can classify."""
    if _has_resolver_reference_scalar_identity(reference):
        return True

    if resolver_semantic_locator_components_from_payload(reference) is not None:
        return True

    if _has_equation_reference_payload(reference):
        return True

    if _is_strict_int(reference.get("resolved_index")):
        return True

    return False


def _validate_resolver_reference_payload(
    reference: Mapping[str, Any],
    *,
    position: int,
    reference_index: int,
) -> ResolverReferencePayload:
    context = f"resolver statement at position {position} reference {reference_index}"
    kind = reference.get("kind")
    if kind is not None:
        if not isinstance(kind, str):
            raise ValueError(f"{context} field 'kind' must be a string")
        if kind not in RESOLVER_REFERENCE_KINDS:
            raise ValueError(
                f"{context} field 'kind' must be one of "
                f"{sorted(RESOLVER_REFERENCE_KINDS)}"
            )

    _validate_resolver_reference_scalar_fields(reference, context=context)
    _validate_resolver_reference_list_fields(reference, context=context)
    if "equation_reference" in reference:
        value = reference["equation_reference"]
        if not isinstance(value, bool):
            raise ValueError(f"{context} field 'equation_reference' must be a boolean")
    if not _has_meaningful_resolver_reference_field(reference):
        raise ValueError(f"{context} must contain a supported reference identity field")
    return dict(reference)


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
    """Project and validate inputs before mutable resolver traversal begins."""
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
    "ResolverSemanticLocatorComponents",
    "UsedByReferencePayload",
    "UsedByStatementPayload",
    "build_internal_reference_resolver_statements",
    "build_reference_resolver_statements",
    "required_resolver_reference_list",
    "resolver_semantic_locator_components_from_payload",
]
