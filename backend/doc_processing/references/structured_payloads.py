from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, Required, TypedDict, cast

from doc_processing.references.identity import (
    REFERENCE_IDENTITY_CATEGORIES,
    ReferenceIdentityCategory,
    reference_identity_from_payload,
)


StructuredReferenceFieldValidationMode = Literal["resolver", "audit"]
StructuredReferenceKind = Literal[
    "absolute",
    "relative",
    "semantic",
    "candidate",
    "unresolved",
]

STRUCTURED_REFERENCE_KINDS: set[StructuredReferenceKind] = {
    "absolute",
    "relative",
    "semantic",
    "candidate",
    "unresolved",
}


class StructuredReferenceIdentityPayload(TypedDict, total=False):
    category: Required[ReferenceIdentityCategory]
    signature: Required[str]
    statement_type: str
    locator: str
    citation_items: list[str]


class StructuredCandidateResolutionPayload(TypedDict, total=False):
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


class StructuredEquationLinkPayload(TypedDict, total=False):
    status: str
    equation_labels: list[str]
    search_mode: str
    statement_anchor_bboxes: list[dict[str, Any]]
    equation_bbox_matches: list[dict[str, Any]]
    linked_statement_indices: list[int]
    linked_bbox_refs: list[dict[str, Any]]


class NoKindRawStructuredReferencePayload(TypedDict, total=False):
    raw: Required[str]
    resolved_index: int | None
    resolved_indices: list[int]
    resolved_type: str | None
    resolution_method: str
    resolution_confidence: str
    analysis_status: str


class AbsoluteStructuredReferencePayload(TypedDict, total=False):
    raw: Required[str]
    kind: Required[Literal["absolute"]]
    citation: Required[str | None]
    target: Required[str | None]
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
    citation_reference: bool
    equation_labels: list[str]
    equation_reference: bool
    resolved_index: int | None
    resolved_indices: list[int]
    resolved_type: str | None
    resolution_method: str
    resolution_confidence: str
    resolution_status: str
    analysis_status: str
    candidate_resolutions: list[StructuredCandidateResolutionPayload]
    sub_locator: str
    equation_link: StructuredEquationLinkPayload
    target_collection: str | None
    target_index: int | None
    orphaned: bool
    orphan_reason: str
    comparison_identities: list[StructuredReferenceIdentityPayload]


class SemanticStructuredReferencePayload(TypedDict, total=False):
    raw: Required[str]
    kind: Required[Literal["semantic"]]
    citation: Required[str | None]
    target: Required[str | None]
    source_field: str
    derived_from_raw: bool
    derived_citation_item: str
    _command: str
    _confidence_tier: str
    _citation_item: str
    _citation_items: list[str]
    citation_items: list[str]
    citation_locator: str
    citation_reference: bool
    citation_statement_name: str
    citation_statement_number: str
    citation_statement_type: str
    resolved_index: int | None
    resolved_indices: list[int]
    resolved_type: str | None
    resolution_method: str
    resolution_confidence: str
    resolution_status: str
    analysis_status: str
    sub_locator: str
    target_collection: str | None
    target_index: int | None
    orphaned: bool
    orphan_reason: str
    comparison_identities: list[StructuredReferenceIdentityPayload]


class RelativeStructuredReferencePayload(TypedDict, total=False):
    raw: Required[str]
    kind: Required[Literal["relative"]]
    citation: Required[str | None]
    target: Required[str | None]
    source_field: str
    resolved_index: int | None
    resolved_indices: list[int]
    resolved_type: str | None
    resolution_method: str
    resolution_confidence: str
    resolution_status: str
    analysis_status: str
    target_collection: str | None
    target_index: int | None
    orphaned: bool
    orphan_reason: str
    comparison_identities: list[StructuredReferenceIdentityPayload]


class CandidateStructuredReferencePayload(TypedDict, total=False):
    raw: str
    kind: Required[Literal["candidate"]]
    candidate_resolutions: Required[list[StructuredCandidateResolutionPayload]]
    resolution_method: str
    resolution_confidence: str
    analysis_status: str


class UnresolvedStructuredReferencePayload(TypedDict, total=False):
    raw: str
    kind: Required[Literal["unresolved"]]
    citation: str | None
    target: str | None
    source_field: str
    resolution_method: str
    resolution_confidence: str
    resolution_status: str
    analysis_status: str
    target_collection: str | None
    target_index: int | None
    orphaned: bool
    orphan_reason: str
    comparison_identities: list[StructuredReferenceIdentityPayload]


ValidatedStructuredReferencePayload = (
    NoKindRawStructuredReferencePayload
    | AbsoluteStructuredReferencePayload
    | SemanticStructuredReferencePayload
    | RelativeStructuredReferencePayload
    | CandidateStructuredReferencePayload
    | UnresolvedStructuredReferencePayload
)

STRUCTURED_REFERENCE_CANDIDATE_STRING_FIELDS = frozenset(
    {
        "locality_field",
        "requested_label",
    }
)
STRUCTURED_REFERENCE_CANDIDATE_OPTIONAL_STRING_FIELDS = frozenset({"type"})
STRUCTURED_REFERENCE_CANDIDATE_BOOL_FIELDS = frozenset(
    {
        "self_link",
        "label_match_target",
        "label_match_raw",
        "typed_suffix_match",
    }
)
STRUCTURED_REFERENCE_CANDIDATE_INT_FIELDS = frozenset(
    {"index", "index_distance", "locality_distance"}
)
STRUCTURED_REFERENCE_CANDIDATE_FLOAT_FIELDS = frozenset(
    {"locality_distance_units", "score"}
)
STRUCTURED_REFERENCE_CANDIDATE_STRING_LIST_FIELDS = frozenset({"labels"})
STRUCTURED_REFERENCE_CANDIDATE_FIELDS = frozenset().union(
    STRUCTURED_REFERENCE_CANDIDATE_STRING_FIELDS,
    STRUCTURED_REFERENCE_CANDIDATE_OPTIONAL_STRING_FIELDS,
    STRUCTURED_REFERENCE_CANDIDATE_BOOL_FIELDS,
    STRUCTURED_REFERENCE_CANDIDATE_INT_FIELDS,
    STRUCTURED_REFERENCE_CANDIDATE_FLOAT_FIELDS,
    STRUCTURED_REFERENCE_CANDIDATE_STRING_LIST_FIELDS,
)

STRUCTURED_REFERENCE_EQUATION_LINK_STRING_FIELDS = frozenset({"status", "search_mode"})
STRUCTURED_REFERENCE_EQUATION_LINK_STRING_LIST_FIELDS = frozenset({"equation_labels"})
STRUCTURED_REFERENCE_EQUATION_LINK_INT_LIST_FIELDS = frozenset(
    {"linked_statement_indices"}
)
STRUCTURED_REFERENCE_EQUATION_LINK_OBJECT_LIST_FIELDS = frozenset(
    {
        "statement_anchor_bboxes",
        "equation_bbox_matches",
        "linked_bbox_refs",
    }
)
STRUCTURED_REFERENCE_EQUATION_LINK_FIELDS = frozenset().union(
    STRUCTURED_REFERENCE_EQUATION_LINK_STRING_FIELDS,
    STRUCTURED_REFERENCE_EQUATION_LINK_STRING_LIST_FIELDS,
    STRUCTURED_REFERENCE_EQUATION_LINK_INT_LIST_FIELDS,
    STRUCTURED_REFERENCE_EQUATION_LINK_OBJECT_LIST_FIELDS,
)

_STRING_FIELDS = frozenset(
    {
        "raw",
        "source_field",
        "group_member_raw",
        "derived_citation_item",
        "_command",
        "_confidence_tier",
        "_parsed_label",
        "_parsed_type",
        "_ref_label",
        "_citation_item",
        "parsed_statement_number",
        "parsed_statement_type",
        "citation_locator",
        "citation_statement_name",
        "citation_statement_number",
        "citation_statement_type",
        "resolution_method",
        "resolution_confidence",
        "resolution_status",
        "analysis_status",
        "sub_locator",
        "orphan_reason",
    }
)
_OPTIONAL_STRING_FIELDS = frozenset(
    {"citation", "target", "resolved_type", "target_collection"}
)
_BOOL_FIELDS = frozenset(
    {
        "grouped_atomic",
        "derived_from_raw",
        "_textual_absolute",
        "citation_reference",
        "equation_reference",
        "orphaned",
    }
)
_STRING_LIST_FIELDS = frozenset(
    {"_citation_items", "_equation_labels", "citation_items", "equation_labels"}
)
_INT_FIELDS = frozenset({"resolved_index", "target_index"})
_INT_LIST_FIELDS = frozenset({"resolved_indices"})

STRUCTURED_REFERENCE_FIELDS = frozenset().union(
    _STRING_FIELDS,
    {"kind"},
    _OPTIONAL_STRING_FIELDS,
    _BOOL_FIELDS,
    _STRING_LIST_FIELDS,
    _INT_FIELDS,
    _INT_LIST_FIELDS,
    {
        "candidate_resolutions",
        "equation_link",
        "comparison_identities",
    },
)

STRUCTURED_REFERENCE_MEANINGFUL_FIELDS = frozenset(
    {
        "raw",
        "citation",
        "target",
        "_parsed_label",
        "_parsed_type",
        "_ref_label",
        "_citation_item",
        "_citation_items",
        "_equation_labels",
        "parsed_statement_number",
        "parsed_statement_type",
        "citation_items",
        "citation_locator",
        "citation_statement_number",
        "citation_statement_type",
        "equation_labels",
        "resolved_index",
        "resolved_indices",
        "resolution_status",
        "analysis_status",
        "target_collection",
        "target_index",
        "group_member_raw",
        "candidate_resolutions",
        "comparison_identities",
    }
)

_NO_KIND_RAW_FIELDS = frozenset(
    {
        "raw",
        "resolved_index",
        "resolved_indices",
        "resolved_type",
        "resolution_method",
        "resolution_confidence",
        "analysis_status",
    }
)
_ABSOLUTE_BASE_FIELDS = frozenset(
    {
        "raw",
        "kind",
        "citation",
        "target",
        "source_field",
        "group_member_raw",
        "grouped_atomic",
        "derived_from_raw",
        "_command",
        "_confidence_tier",
        "_parsed_label",
        "_parsed_type",
        "_ref_label",
        "_textual_absolute",
        "_equation_labels",
        "parsed_statement_number",
        "parsed_statement_type",
        "equation_labels",
        "equation_reference",
        "resolved_index",
        "resolved_indices",
        "resolved_type",
        "resolution_method",
        "resolution_confidence",
        "resolution_status",
        "analysis_status",
        "sub_locator",
        "target_collection",
        "target_index",
        "orphaned",
        "orphan_reason",
        "comparison_identities",
    }
)
_ABSOLUTE_RESOLVED_ONLY_FIELDS = frozenset(
    {
        "derived_citation_item",
        "_citation_item",
        "_citation_items",
        "citation_items",
        "citation_locator",
        "citation_statement_name",
        "citation_statement_number",
        "citation_statement_type",
        "citation_reference",
        "candidate_resolutions",
        "equation_link",
    }
)
_SEMANTIC_FIELDS = frozenset(
    {
        "raw",
        "kind",
        "citation",
        "target",
        "source_field",
        "derived_from_raw",
        "derived_citation_item",
        "_command",
        "_confidence_tier",
        "_citation_item",
        "_citation_items",
        "citation_items",
        "citation_locator",
        "citation_reference",
        "citation_statement_name",
        "citation_statement_number",
        "citation_statement_type",
        "resolved_index",
        "resolved_indices",
        "resolved_type",
        "resolution_method",
        "resolution_confidence",
        "resolution_status",
        "analysis_status",
        "sub_locator",
        "target_collection",
        "target_index",
        "orphaned",
        "orphan_reason",
        "comparison_identities",
    }
)
_RELATIVE_FIELDS = frozenset(
    {
        "raw",
        "kind",
        "citation",
        "target",
        "source_field",
        "resolved_index",
        "resolved_indices",
        "resolved_type",
        "resolution_method",
        "resolution_confidence",
        "resolution_status",
        "analysis_status",
        "target_collection",
        "target_index",
        "orphaned",
        "orphan_reason",
        "comparison_identities",
    }
)
_CANDIDATE_FIELDS = frozenset(
    {
        "raw",
        "kind",
        "candidate_resolutions",
        "resolution_method",
        "resolution_confidence",
        "analysis_status",
    }
)
_UNRESOLVED_FIELDS = frozenset(
    {
        "raw",
        "kind",
        "citation",
        "target",
        "source_field",
        "resolution_method",
        "resolution_confidence",
        "resolution_status",
        "analysis_status",
        "target_collection",
        "target_index",
        "orphaned",
        "orphan_reason",
        "comparison_identities",
    }
)
_RESOLVER_OUTPUT_MARKER_FIELDS = frozenset(
    {
        "resolution_method",
        "resolution_confidence",
        "resolution_status",
        "analysis_status",
        "resolved_index",
        "resolved_indices",
        "target_collection",
        "target_index",
        "orphaned",
        "orphan_reason",
    }
)
_NON_COMPARABLE_STATE_FIELDS = frozenset(
    {
        "resolution_status",
        "analysis_status",
        "target_collection",
        "target_index",
        "orphaned",
        "orphan_reason",
    }
)


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def has_meaningful_structured_reference_field(reference: Mapping[str, Any]) -> bool:
    for field_name in STRUCTURED_REFERENCE_MEANINGFUL_FIELDS:
        if field_name not in reference:
            continue
        value = reference[field_name]
        if isinstance(value, str):
            if value.strip():
                return True
            continue
        if isinstance(value, list):
            if value:
                return True
            continue
        if value is not None:
            return True
    return False


def _field_label(mode: StructuredReferenceFieldValidationMode, field_name: str) -> str:
    if mode == "resolver":
        return f"field {field_name!r}"
    return field_name


def _reject_unsupported_keys(
    payload: Mapping[str, Any],
    allowed_fields: frozenset[str],
    *,
    context: str,
) -> None:
    unexpected_keys = set(payload) - allowed_fields
    if unexpected_keys:
        raise ValueError(
            f"{context} has unsupported reference key(s): {sorted(unexpected_keys)}"
        )


def _validate_string_list(value: object, *, context: str, field_name: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{context} {field_name} must be a list of strings")
    items: list[str] = []
    for item_index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"{context} {field_name}[{item_index}] must be a non-empty string"
            )
        items.append(item)
    return items


def _validate_int_list(value: object, *, context: str, field_name: str) -> list[int]:
    if not isinstance(value, list) or not all(_is_strict_int(item) for item in value):
        raise ValueError(f"{context} {field_name} must be a list of integers")
    return list(value)


def _validate_object_list(
    value: object, *, context: str, field_name: str
) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError(f"{context} {field_name} must be a list of objects")
    objects: list[dict[str, Any]] = []
    for item_index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ValueError(f"{context} {field_name}[{item_index}] must be an object")
        objects.append(dict(item))
    return objects


def _required_non_empty_string(
    payload: Mapping[str, Any],
    key: str,
    *,
    context: str,
    mode: StructuredReferenceFieldValidationMode,
) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"{context} {_field_label(mode, key)} must be a non-empty string"
        )
    return value


def _required_optional_string(
    payload: Mapping[str, Any],
    key: str,
    *,
    context: str,
    mode: StructuredReferenceFieldValidationMode,
) -> str | None:
    if key not in payload:
        raise ValueError(f"{context} {_field_label(mode, key)} is required")
    value = payload[key]
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{context} {_field_label(mode, key)} must be string|null")
    return value


def _require_kind(
    payload: Mapping[str, Any],
    expected: StructuredReferenceKind,
    *,
    context: str,
    mode: StructuredReferenceFieldValidationMode,
) -> StructuredReferenceKind:
    value = payload.get("kind")
    if value != expected:
        raise ValueError(f"{context} {_field_label(mode, 'kind')} must be {expected!r}")
    return expected


def _copy_optional_string_fields(
    payload: Mapping[str, Any],
    validated: dict[str, Any],
    allowed_fields: frozenset[str],
    *,
    context: str,
    mode: StructuredReferenceFieldValidationMode,
) -> None:
    for field_name in _STRING_FIELDS & allowed_fields:
        if field_name in {"raw"} or field_name not in payload:
            continue
        value = payload[field_name]
        if not isinstance(value, str):
            raise ValueError(
                f"{context} {_field_label(mode, field_name)} must be a string"
            )
        validated[field_name] = value

    for field_name in _OPTIONAL_STRING_FIELDS & allowed_fields:
        if field_name in {"citation", "target"} or field_name not in payload:
            continue
        value = payload[field_name]
        if value is not None and not isinstance(value, str):
            raise ValueError(
                f"{context} {_field_label(mode, field_name)} must be string|null"
            )
        validated[field_name] = value


def _copy_optional_scalar_fields(
    payload: Mapping[str, Any],
    validated: dict[str, Any],
    allowed_fields: frozenset[str],
    *,
    context: str,
    mode: StructuredReferenceFieldValidationMode,
) -> None:
    for field_name in _BOOL_FIELDS & allowed_fields:
        if field_name in payload:
            value = payload[field_name]
            if not isinstance(value, bool):
                raise ValueError(
                    f"{context} {_field_label(mode, field_name)} must be a boolean"
                )
            validated[field_name] = value

    for field_name in _STRING_LIST_FIELDS & allowed_fields:
        if field_name in payload:
            validated[field_name] = _validate_string_list(
                payload[field_name],
                context=context,
                field_name=_field_label(mode, field_name),
            )

    for field_name in _INT_FIELDS & allowed_fields:
        if field_name in payload:
            value = payload[field_name]
            if value is not None and not _is_strict_int(value):
                raise ValueError(
                    f"{context} {_field_label(mode, field_name)} must be integer|null"
                )
            validated[field_name] = value

    for field_name in _INT_LIST_FIELDS & allowed_fields:
        if field_name in payload:
            validated[field_name] = _validate_int_list(
                payload[field_name],
                context=context,
                field_name=_field_label(mode, field_name),
            )


def _copy_common_optional_fields(
    payload: Mapping[str, Any],
    validated: dict[str, Any],
    allowed_fields: frozenset[str],
    *,
    context: str,
    mode: StructuredReferenceFieldValidationMode,
) -> None:
    _copy_optional_string_fields(
        payload, validated, allowed_fields, context=context, mode=mode
    )
    _copy_optional_scalar_fields(
        payload, validated, allowed_fields, context=context, mode=mode
    )
    if "comparison_identities" in payload and "comparison_identities" in allowed_fields:
        validated["comparison_identities"] = validate_reference_identity_payloads(
            payload["comparison_identities"],
            context=context,
        )


def _validate_structured_candidate_resolution(
    candidate: Mapping[str, Any],
    *,
    context: str,
    mode: StructuredReferenceFieldValidationMode,
) -> StructuredCandidateResolutionPayload:
    unexpected_keys = set(candidate) - STRUCTURED_REFERENCE_CANDIDATE_FIELDS
    if unexpected_keys:
        raise ValueError(
            f"{context} has unsupported candidate_resolutions key(s): "
            f"{sorted(unexpected_keys)}"
        )

    validated: StructuredCandidateResolutionPayload = {}
    for field_name in STRUCTURED_REFERENCE_CANDIDATE_STRING_FIELDS:
        if field_name in candidate:
            value = candidate[field_name]
            if not isinstance(value, str):
                raise ValueError(
                    f"{context} {_field_label(mode, field_name)} must be a string"
                )
            validated[field_name] = value
    for field_name in STRUCTURED_REFERENCE_CANDIDATE_OPTIONAL_STRING_FIELDS:
        if field_name in candidate:
            value = candidate[field_name]
            if value is not None and not isinstance(value, str):
                raise ValueError(
                    f"{context} {_field_label(mode, field_name)} must be string|null"
                )
            validated[field_name] = value
    for field_name in STRUCTURED_REFERENCE_CANDIDATE_BOOL_FIELDS:
        if field_name in candidate:
            value = candidate[field_name]
            if not isinstance(value, bool):
                raise ValueError(
                    f"{context} {_field_label(mode, field_name)} must be a boolean"
                )
            validated[field_name] = value
    for field_name in STRUCTURED_REFERENCE_CANDIDATE_INT_FIELDS:
        if field_name in candidate:
            value = candidate[field_name]
            if not _is_strict_int(value):
                raise ValueError(
                    f"{context} {_field_label(mode, field_name)} must be an integer"
                )
            validated[field_name] = value
    for field_name in STRUCTURED_REFERENCE_CANDIDATE_FLOAT_FIELDS:
        if field_name in candidate:
            value = candidate[field_name]
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(
                    f"{context} {_field_label(mode, field_name)} must be a number"
                )
            validated[field_name] = float(value)
    for field_name in STRUCTURED_REFERENCE_CANDIDATE_STRING_LIST_FIELDS:
        if field_name in candidate:
            validated[field_name] = _validate_string_list(
                candidate[field_name],
                context=context,
                field_name=_field_label(mode, field_name),
            )
    return validated


def _validate_candidate_resolutions(
    value: object,
    *,
    context: str,
    mode: StructuredReferenceFieldValidationMode,
) -> list[StructuredCandidateResolutionPayload]:
    if not isinstance(value, list):
        raise ValueError(
            f"{context} {_field_label(mode, 'candidate_resolutions')} must be a list"
        )
    if not value:
        raise ValueError(
            f"{context} {_field_label(mode, 'candidate_resolutions')} "
            "must be a non-empty list"
        )
    candidates: list[StructuredCandidateResolutionPayload] = []
    for candidate_index, candidate in enumerate(value):
        candidate_context = f"{context} candidate_resolutions[{candidate_index}]"
        if not isinstance(candidate, Mapping):
            raise ValueError(f"{candidate_context} must be an object")
        candidates.append(
            _validate_structured_candidate_resolution(
                candidate, context=candidate_context, mode=mode
            )
        )
    return candidates


def _validate_equation_link(
    equation_link: Mapping[str, Any],
    *,
    context: str,
    mode: StructuredReferenceFieldValidationMode,
) -> StructuredEquationLinkPayload:
    unexpected_keys = set(equation_link) - STRUCTURED_REFERENCE_EQUATION_LINK_FIELDS
    if unexpected_keys:
        raise ValueError(
            f"{context} has unsupported equation_link key(s): {sorted(unexpected_keys)}"
        )

    validated: StructuredEquationLinkPayload = {}
    for field_name in STRUCTURED_REFERENCE_EQUATION_LINK_STRING_FIELDS:
        if field_name in equation_link:
            value = equation_link[field_name]
            if not isinstance(value, str):
                raise ValueError(
                    f"{context} {_field_label(mode, field_name)} must be a string"
                )
            validated[field_name] = value
    for field_name in STRUCTURED_REFERENCE_EQUATION_LINK_STRING_LIST_FIELDS:
        if field_name in equation_link:
            validated[field_name] = _validate_string_list(
                equation_link[field_name],
                context=context,
                field_name=_field_label(mode, field_name),
            )
    for field_name in STRUCTURED_REFERENCE_EQUATION_LINK_INT_LIST_FIELDS:
        if field_name in equation_link:
            validated[field_name] = _validate_int_list(
                equation_link[field_name],
                context=context,
                field_name=_field_label(mode, field_name),
            )
    for field_name in STRUCTURED_REFERENCE_EQUATION_LINK_OBJECT_LIST_FIELDS:
        if field_name in equation_link:
            validated[field_name] = _validate_object_list(
                equation_link[field_name],
                context=context,
                field_name=_field_label(mode, field_name),
            )
    return validated


def _validate_reference_identity_dict(
    identity: Mapping[str, Any],
    *,
    context: str,
) -> StructuredReferenceIdentityPayload:
    canonical = reference_identity_from_payload(identity, context=context)
    validated: StructuredReferenceIdentityPayload = {
        "category": canonical.category,
        "signature": canonical.signature,
    }
    if canonical.statement_type is not None:
        validated["statement_type"] = canonical.statement_type
    if canonical.locator is not None:
        validated["locator"] = canonical.locator
    if canonical.citation_items:
        validated["citation_items"] = list(canonical.citation_items)
    return validated


def validate_reference_identity_payload(
    identity: Mapping[str, Any],
    *,
    context: str,
) -> StructuredReferenceIdentityPayload:
    return _validate_reference_identity_dict(identity, context=context)


def validate_reference_identity_payloads(
    identities: object,
    *,
    context: str,
) -> list[StructuredReferenceIdentityPayload]:
    if not isinstance(identities, list):
        raise ValueError(f"{context} comparison_identities must be a list")

    validated: list[StructuredReferenceIdentityPayload] = []
    for identity_index, identity in enumerate(identities):
        identity_context = f"{context} comparison_identities[{identity_index}]"
        if not isinstance(identity, Mapping):
            raise ValueError(f"{identity_context} must be an object")
        validated.append(
            validate_reference_identity_payload(
                identity,
                context=identity_context,
            )
        )
    return validated


def _validate_no_kind_raw_reference(
    reference: Mapping[str, Any],
    *,
    context: str,
    mode: StructuredReferenceFieldValidationMode,
) -> NoKindRawStructuredReferencePayload:
    _reject_unsupported_keys(reference, _NO_KIND_RAW_FIELDS, context=context)
    validated: dict[str, Any] = {
        "raw": _required_non_empty_string(reference, "raw", context=context, mode=mode)
    }
    _copy_common_optional_fields(
        reference, validated, _NO_KIND_RAW_FIELDS, context=context, mode=mode
    )
    return cast(NoKindRawStructuredReferencePayload, validated)


def _validate_absolute_reference(
    reference: Mapping[str, Any],
    *,
    context: str,
    mode: StructuredReferenceFieldValidationMode,
) -> AbsoluteStructuredReferencePayload:
    allowed_fields = _ABSOLUTE_BASE_FIELDS
    if set(reference) & _RESOLVER_OUTPUT_MARKER_FIELDS:
        allowed_fields = allowed_fields | _ABSOLUTE_RESOLVED_ONLY_FIELDS
    _reject_unsupported_keys(reference, allowed_fields, context=context)

    validated: dict[str, Any] = {
        "raw": _required_non_empty_string(reference, "raw", context=context, mode=mode),
        "kind": "absolute",
        "citation": _required_optional_string(
            reference, "citation", context=context, mode=mode
        ),
        "target": _required_optional_string(
            reference, "target", context=context, mode=mode
        ),
    }
    _require_kind(reference, "absolute", context=context, mode=mode)
    _copy_common_optional_fields(
        reference, validated, allowed_fields, context=context, mode=mode
    )

    if "candidate_resolutions" in reference:
        if "resolution_method" not in reference:
            raise ValueError(
                f"{context} {_field_label(mode, 'candidate_resolutions')} "
                "requires resolution_method"
            )
        validated["candidate_resolutions"] = _validate_candidate_resolutions(
            reference["candidate_resolutions"], context=context, mode=mode
        )
    if "equation_link" in reference:
        if not set(reference) & _RESOLVER_OUTPUT_MARKER_FIELDS:
            raise ValueError(
                f"{context} {_field_label(mode, 'equation_link')} "
                "requires resolver output metadata"
            )
        equation_link = reference["equation_link"]
        if not isinstance(equation_link, Mapping):
            raise ValueError(
                f"{context} {_field_label(mode, 'equation_link')} must be an object"
            )
        validated["equation_link"] = _validate_equation_link(
            equation_link, context=f"{context} equation_link", mode=mode
        )
    return cast(AbsoluteStructuredReferencePayload, validated)


def _validate_semantic_reference(
    reference: Mapping[str, Any],
    *,
    context: str,
    mode: StructuredReferenceFieldValidationMode,
) -> SemanticStructuredReferencePayload:
    _reject_unsupported_keys(reference, _SEMANTIC_FIELDS, context=context)
    validated: dict[str, Any] = {
        "raw": _required_non_empty_string(reference, "raw", context=context, mode=mode),
        "kind": "semantic",
        "citation": _required_optional_string(
            reference, "citation", context=context, mode=mode
        ),
        "target": _required_optional_string(
            reference, "target", context=context, mode=mode
        ),
    }
    _require_kind(reference, "semantic", context=context, mode=mode)
    _copy_common_optional_fields(
        reference, validated, _SEMANTIC_FIELDS, context=context, mode=mode
    )
    return cast(SemanticStructuredReferencePayload, validated)


def _validate_relative_reference(
    reference: Mapping[str, Any],
    *,
    context: str,
    mode: StructuredReferenceFieldValidationMode,
) -> RelativeStructuredReferencePayload:
    _reject_unsupported_keys(reference, _RELATIVE_FIELDS, context=context)
    validated: dict[str, Any] = {
        "raw": _required_non_empty_string(reference, "raw", context=context, mode=mode),
        "kind": "relative",
        "citation": _required_optional_string(
            reference, "citation", context=context, mode=mode
        ),
        "target": _required_optional_string(
            reference, "target", context=context, mode=mode
        ),
    }
    _require_kind(reference, "relative", context=context, mode=mode)
    _copy_common_optional_fields(
        reference, validated, _RELATIVE_FIELDS, context=context, mode=mode
    )
    return cast(RelativeStructuredReferencePayload, validated)


def _validate_candidate_reference(
    reference: Mapping[str, Any],
    *,
    context: str,
    mode: StructuredReferenceFieldValidationMode,
) -> CandidateStructuredReferencePayload:
    _reject_unsupported_keys(reference, _CANDIDATE_FIELDS, context=context)
    _require_kind(reference, "candidate", context=context, mode=mode)
    validated: dict[str, Any] = {
        "kind": "candidate",
        "candidate_resolutions": _validate_candidate_resolutions(
            reference.get("candidate_resolutions"), context=context, mode=mode
        ),
    }
    if "raw" in reference:
        validated["raw"] = _required_non_empty_string(
            reference, "raw", context=context, mode=mode
        )
    _copy_common_optional_fields(
        reference, validated, _CANDIDATE_FIELDS, context=context, mode=mode
    )
    return cast(CandidateStructuredReferencePayload, validated)


def _validate_unresolved_reference(
    reference: Mapping[str, Any],
    *,
    context: str,
    mode: StructuredReferenceFieldValidationMode,
) -> UnresolvedStructuredReferencePayload:
    _reject_unsupported_keys(reference, _UNRESOLVED_FIELDS, context=context)
    _require_kind(reference, "unresolved", context=context, mode=mode)
    has_raw = isinstance(reference.get("raw"), str) and bool(reference["raw"].strip())
    has_state = bool(set(reference) & _NON_COMPARABLE_STATE_FIELDS)
    if not has_raw and not has_state:
        raise ValueError(
            f"{context} must contain non-empty raw or explicit non-comparable state"
        )

    validated: dict[str, Any] = {"kind": "unresolved"}
    if "raw" in reference:
        validated["raw"] = _required_non_empty_string(
            reference, "raw", context=context, mode=mode
        )
    if "citation" in reference:
        value = reference["citation"]
        if value is not None and not isinstance(value, str):
            raise ValueError(
                f"{context} {_field_label(mode, 'citation')} must be string|null"
            )
        validated["citation"] = value
    if "target" in reference:
        value = reference["target"]
        if value is not None and not isinstance(value, str):
            raise ValueError(
                f"{context} {_field_label(mode, 'target')} must be string|null"
            )
        validated["target"] = value
    _copy_common_optional_fields(
        reference, validated, _UNRESOLVED_FIELDS, context=context, mode=mode
    )
    return cast(UnresolvedStructuredReferencePayload, validated)


def validate_structured_reference_fields(
    reference: Mapping[str, Any],
    *,
    context: str,
    mode: StructuredReferenceFieldValidationMode,
) -> ValidatedStructuredReferencePayload:
    unexpected_keys = set(reference) - STRUCTURED_REFERENCE_FIELDS
    if unexpected_keys:
        raise ValueError(
            f"{context} has unsupported reference key(s): {sorted(unexpected_keys)}"
        )

    if "kind" not in reference:
        return _validate_no_kind_raw_reference(reference, context=context, mode=mode)

    value = reference["kind"]
    if not isinstance(value, str):
        raise ValueError(f"{context} {_field_label(mode, 'kind')} must be a string")
    kind = value.strip().lower()
    if kind not in STRUCTURED_REFERENCE_KINDS:
        raise ValueError(
            f"{context} {_field_label(mode, 'kind')} must be one of "
            f"{sorted(STRUCTURED_REFERENCE_KINDS)}"
        )

    if kind == "absolute":
        return _validate_absolute_reference(reference, context=context, mode=mode)
    if kind == "semantic":
        return _validate_semantic_reference(reference, context=context, mode=mode)
    if kind == "relative":
        return _validate_relative_reference(reference, context=context, mode=mode)
    if kind == "candidate":
        return _validate_candidate_reference(reference, context=context, mode=mode)
    return _validate_unresolved_reference(reference, context=context, mode=mode)


__all__ = [
    "REFERENCE_IDENTITY_CATEGORIES",
    "STRUCTURED_REFERENCE_FIELDS",
    "STRUCTURED_REFERENCE_KINDS",
    "STRUCTURED_REFERENCE_MEANINGFUL_FIELDS",
    "AbsoluteStructuredReferencePayload",
    "CandidateStructuredReferencePayload",
    "NoKindRawStructuredReferencePayload",
    "RelativeStructuredReferencePayload",
    "SemanticStructuredReferencePayload",
    "StructuredCandidateResolutionPayload",
    "StructuredEquationLinkPayload",
    "StructuredReferenceIdentityPayload",
    "StructuredReferenceKind",
    "UnresolvedStructuredReferencePayload",
    "ValidatedStructuredReferencePayload",
    "has_meaningful_structured_reference_field",
    "validate_reference_identity_payload",
    "validate_reference_identity_payloads",
    "validate_structured_reference_fields",
]
