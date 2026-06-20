from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, Required, TypedDict, cast

from doc_processing.references.identity import ReferenceIdentityCategory


StructuredReferenceFieldValidationMode = Literal["resolver", "audit"]
StructuredReferenceKind = Literal[
    "absolute",
    "relative",
    "semantic",
    "raw_text",
    "raw-text",
    "grouped",
    "candidate",
    "unresolved",
]

STRUCTURED_REFERENCE_KINDS: set[StructuredReferenceKind] = {
    "absolute",
    "relative",
    "semantic",
    "raw_text",
    "raw-text",
    "grouped",
    "candidate",
    "unresolved",
}
REFERENCE_IDENTITY_CATEGORIES: set[ReferenceIdentityCategory] = {
    "statement",
    "equation",
    "semantic_locator",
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


class ValidatedStructuredReferencePayload(TypedDict, total=False):
    raw: str
    kind: StructuredReferenceKind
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
    candidate_resolutions: list[StructuredCandidateResolutionPayload]
    sub_locator: str
    equation_link: StructuredEquationLinkPayload
    target_collection: str | None
    target_index: int | None
    orphaned: bool
    orphan_reason: str
    comparison_identities: list[StructuredReferenceIdentityPayload]


STRUCTURED_REFERENCE_STRING_FIELDS = frozenset(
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
STRUCTURED_REFERENCE_KIND_FIELDS = frozenset({"kind"})
STRUCTURED_REFERENCE_OPTIONAL_STRING_FIELDS = frozenset(
    {"citation", "target", "resolved_type", "target_collection"}
)
STRUCTURED_REFERENCE_BOOL_FIELDS = frozenset(
    {
        "grouped_atomic",
        "derived_from_raw",
        "_textual_absolute",
        "citation_reference",
        "equation_reference",
        "orphaned",
    }
)
STRUCTURED_REFERENCE_STRING_LIST_FIELDS = frozenset(
    {"_citation_items", "_equation_labels", "citation_items", "equation_labels"}
)
STRUCTURED_REFERENCE_INT_FIELDS = frozenset({"resolved_index", "target_index"})
STRUCTURED_REFERENCE_INT_LIST_FIELDS = frozenset({"resolved_indices"})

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

STRUCTURED_REFERENCE_FIELDS = frozenset().union(
    STRUCTURED_REFERENCE_STRING_FIELDS,
    STRUCTURED_REFERENCE_KIND_FIELDS,
    STRUCTURED_REFERENCE_OPTIONAL_STRING_FIELDS,
    STRUCTURED_REFERENCE_BOOL_FIELDS,
    STRUCTURED_REFERENCE_STRING_LIST_FIELDS,
    STRUCTURED_REFERENCE_INT_FIELDS,
    STRUCTURED_REFERENCE_INT_LIST_FIELDS,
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


def _validate_string_list(value: object, *, context: str, field_name: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{context} {field_name} must be a list of strings")
    for item_index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"{context} {field_name}[{item_index}] must be a non-empty string"
            )
    return list(value)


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
) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} {key} must be a non-empty string")
    return value.strip()


def _absent(payload: Mapping[str, Any], key: str, *, context: str) -> None:
    if key in payload:
        raise ValueError(f"{context} {key} must be absent")


def _required_non_empty_string_list(
    payload: Mapping[str, Any],
    key: str,
    *,
    context: str,
) -> list[str]:
    value = payload.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"{context} {key} must be a non-empty string list")

    items: list[str] = []
    for item_index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"{context} {key}[{item_index}] must be a non-empty string"
            )
        items.append(item.strip())
    return items


def _signature_with_prefix(
    identity: Mapping[str, Any],
    *,
    category: ReferenceIdentityCategory,
    context: str,
) -> str:
    signature = identity.get("signature")
    prefix = f"{category}:"
    if (
        not isinstance(signature, str)
        or not signature
        or not signature.startswith(prefix)
        or not signature.removeprefix(prefix)
    ):
        raise ValueError(
            f"{context} signature must be a non-empty string with {prefix!r} prefix"
        )
    return signature


def _validated_identity_dict(
    identity: StructuredReferenceIdentityPayload,
    *,
    supplied_signature: str,
    context: str,
) -> StructuredReferenceIdentityPayload:
    expected_signature = identity["signature"]
    if supplied_signature != expected_signature:
        raise ValueError(
            f"{context} signature must match canonical identity {expected_signature!r}"
        )
    return identity


def validate_reference_identity_payload(
    identity: Mapping[str, Any],
    *,
    context: str,
) -> StructuredReferenceIdentityPayload:
    allowed_keys = {
        "category",
        "signature",
        "statement_type",
        "locator",
        "citation_items",
    }
    unexpected_keys = set(identity) - allowed_keys
    if unexpected_keys:
        raise ValueError(
            f"{context} has unexpected identity key(s): {sorted(unexpected_keys)}"
        )

    category = identity.get("category")
    if not isinstance(category, str) or category not in REFERENCE_IDENTITY_CATEGORIES:
        raise ValueError(
            f"{context} category must be one of {sorted(REFERENCE_IDENTITY_CATEGORIES)}"
        )
    category = cast(ReferenceIdentityCategory, category)

    signature = _signature_with_prefix(identity, category=category, context=context)

    if category == "statement":
        statement_type = _required_non_empty_string(
            identity, "statement_type", context=context
        )
        locator = _required_non_empty_string(identity, "locator", context=context)
        _absent(identity, "citation_items", context=context)
        return _validated_identity_dict(
            {
                "category": category,
                "signature": f"statement:{statement_type}|{locator}",
                "statement_type": statement_type,
                "locator": locator,
            },
            supplied_signature=signature,
            context=context,
        )

    if category == "equation":
        locator = _required_non_empty_string(identity, "locator", context=context)
        _absent(identity, "statement_type", context=context)
        _absent(identity, "citation_items", context=context)
        return _validated_identity_dict(
            {
                "category": category,
                "signature": f"equation:{locator}",
                "locator": locator,
            },
            supplied_signature=signature,
            context=context,
        )

    statement_type = _required_non_empty_string(
        identity, "statement_type", context=context
    )
    locator = _required_non_empty_string(identity, "locator", context=context)
    citation_items = _required_non_empty_string_list(
        identity, "citation_items", context=context
    )
    return _validated_identity_dict(
        {
            "category": category,
            "signature": (
                f"semantic_locator:{statement_type}|{locator}|"
                f"{','.join(citation_items)}"
            ),
            "statement_type": statement_type,
            "locator": locator,
            "citation_items": citation_items,
        },
        supplied_signature=signature,
        context=context,
    )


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


def _field_label(mode: StructuredReferenceFieldValidationMode, field_name: str) -> str:
    if mode == "resolver":
        return f"field {field_name!r}"
    return field_name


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

    validated: dict[str, Any] = {}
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
    return cast(StructuredCandidateResolutionPayload, validated)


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

    validated: dict[str, Any] = {}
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
    return cast(StructuredEquationLinkPayload, validated)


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

    validated: dict[str, Any] = {}
    if "kind" in reference:
        value = reference["kind"]
        if not isinstance(value, str):
            raise ValueError(f"{context} {_field_label(mode, 'kind')} must be a string")
        kind = value.strip().lower()
        if kind not in STRUCTURED_REFERENCE_KINDS:
            raise ValueError(
                f"{context} {_field_label(mode, 'kind')} must be one of "
                f"{sorted(STRUCTURED_REFERENCE_KINDS)}"
            )
        validated["kind"] = kind

    for field_name in STRUCTURED_REFERENCE_STRING_FIELDS:
        if field_name in reference:
            value = reference[field_name]
            if not isinstance(value, str):
                raise ValueError(
                    f"{context} {_field_label(mode, field_name)} must be a string"
                )
            validated[field_name] = value

    for field_name in STRUCTURED_REFERENCE_OPTIONAL_STRING_FIELDS:
        if field_name in reference:
            value = reference[field_name]
            if value is not None and not isinstance(value, str):
                raise ValueError(
                    f"{context} {_field_label(mode, field_name)} must be string|null"
                )
            validated[field_name] = value

    for field_name in STRUCTURED_REFERENCE_BOOL_FIELDS:
        if field_name in reference:
            value = reference[field_name]
            if not isinstance(value, bool):
                raise ValueError(
                    f"{context} {_field_label(mode, field_name)} must be a boolean"
                )
            validated[field_name] = value

    for field_name in STRUCTURED_REFERENCE_STRING_LIST_FIELDS:
        if field_name in reference:
            validated[field_name] = _validate_string_list(
                reference[field_name],
                context=context,
                field_name=_field_label(mode, field_name),
            )

    for field_name in STRUCTURED_REFERENCE_INT_FIELDS:
        if field_name in reference:
            value = reference[field_name]
            if value is not None and not _is_strict_int(value):
                raise ValueError(
                    f"{context} {_field_label(mode, field_name)} must be integer|null"
                )
            validated[field_name] = value

    for field_name in STRUCTURED_REFERENCE_INT_LIST_FIELDS:
        if field_name in reference:
            validated[field_name] = _validate_int_list(
                reference[field_name],
                context=context,
                field_name=_field_label(mode, field_name),
            )

    if "candidate_resolutions" in reference:
        validated["candidate_resolutions"] = _validate_candidate_resolutions(
            reference["candidate_resolutions"],
            context=context,
            mode=mode,
        )

    if "equation_link" in reference:
        equation_link = reference["equation_link"]
        if not isinstance(equation_link, Mapping):
            raise ValueError(
                f"{context} {_field_label(mode, 'equation_link')} must be an object"
            )
        validated["equation_link"] = _validate_equation_link(
            equation_link,
            context=f"{context} equation_link",
            mode=mode,
        )

    if "comparison_identities" in reference:
        validated["comparison_identities"] = validate_reference_identity_payloads(
            reference["comparison_identities"],
            context=context,
        )

    return cast(ValidatedStructuredReferencePayload, validated)


__all__ = [
    "STRUCTURED_REFERENCE_FIELDS",
    "STRUCTURED_REFERENCE_KINDS",
    "STRUCTURED_REFERENCE_MEANINGFUL_FIELDS",
    "StructuredCandidateResolutionPayload",
    "StructuredEquationLinkPayload",
    "StructuredReferenceIdentityPayload",
    "StructuredReferenceKind",
    "ValidatedStructuredReferencePayload",
    "has_meaningful_structured_reference_field",
    "validate_reference_identity_payload",
    "validate_reference_identity_payloads",
    "validate_structured_reference_fields",
]
