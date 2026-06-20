from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, Required, TypedDict, cast

from doc_processing.latex_utils.references.expansion import expand_grouped_reference
from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical as normalize_reference_label,
    normalize_type,
)
from doc_processing.references.identity import (
    ReferenceIdentity,
    ReferenceIdentityCategory,
    equation_identities,
    parsed_statement_identity,
    reference_identity_to_dict,
    semantic_locator_identity,
)
from doc_processing.references.structured_payloads import (
    validate_structured_reference_fields,
)


ReferenceOrigin = Literal["structured", "programmatic"]
ProgrammaticReferenceKind = Literal["absolute", "relative", "semantic"]
ProgrammaticReferenceSourceField = Literal["statement", "proof"]
StructuredReferenceValidationState = Literal[
    "comparable",
    "unlinked",
    "out_of_scope",
    "analysis_failure",
    "citation",
    "linked_ref_object",
]

REFERENCE_IDENTITY_CATEGORIES: set[ReferenceIdentityCategory] = {
    "statement",
    "equation",
    "semantic_locator",
}
PROGRAMMATIC_REFERENCE_KINDS: set[ProgrammaticReferenceKind] = {
    "absolute",
    "relative",
    "semantic",
}
PROGRAMMATIC_REFERENCE_SOURCE_FIELDS: set[ProgrammaticReferenceSourceField] = {
    "statement",
    "proof",
}


class ReferenceIdentityPayload(TypedDict, total=False):
    category: Required[ReferenceIdentityCategory]
    signature: Required[str]
    statement_type: str
    locator: str
    citation_items: list[str]


class ProgrammaticReferencePayload(TypedDict, total=False):
    raw: Required[str]
    kind: Required[ProgrammaticReferenceKind]
    citation: Required[str | None]
    target: Required[str | None]
    source_field: Required[ProgrammaticReferenceSourceField]
    _citation_item: str
    _citation_items: list[str]
    _confidence_tier: str
    _command: str
    _equation_labels: list[str]
    _parsed_label: str
    _parsed_type: str
    _ref_label: str
    _textual_absolute: bool
    citation_locator: str
    citation_items: list[str]
    citation_reference: bool
    citation_statement_name: str
    citation_statement_number: str
    citation_statement_type: str
    equation_labels: list[str]
    equation_reference: bool
    comparison_identities: list[ReferenceIdentityPayload]
    parsed_statement_number: str
    parsed_statement_type: str


class ReferenceIdentityCarrierPayload(TypedDict, total=False):
    raw: Required[str]
    comparison_identities: Required[list[ReferenceIdentityPayload]]
    source_field: str


class ComparableReferenceEntryPayload(TypedDict, total=False):
    origin: Required[ReferenceOrigin]
    raw: Required[str]
    category: Required[str]
    signature: Required[str]
    normalized_identity: Required[str]
    statement_type: str
    locator: str
    citation_items: list[str]
    source_field: str


class ReferenceMismatchRecordPayload(TypedDict, total=False):
    issue_type: Required[str]
    structured_raw: str | None
    programmatic_raw: str | None
    structured_identity: str | None
    programmatic_identity: str | None
    match_confidence: str
    match_score: dict[str, object]
    structured_best_alternative_margin: float
    programmatic_best_alternative_margin: float
    structured_identities: list[str]
    programmatic_identities: list[str]
    candidate_pairs: list[dict[str, object]]


class StructuredReferenceValidationPayload(TypedDict):
    reference: dict[str, Any]
    comparable_entries: list[ComparableReferenceEntryPayload]
    state: StructuredReferenceValidationState


def annotate_programmatic_reference_identity(ref_copy: dict[str, Any]) -> None:
    parsed = parsed_statement_identity(ref_copy)
    if parsed is not None:
        parsed_type, parsed_number = parsed
        ref_copy["parsed_statement_type"] = parsed_type
        ref_copy["parsed_statement_number"] = parsed_number


def to_programmatic_reference_identities(
    ref: Mapping[str, Any],
) -> list[ReferenceIdentityPayload]:
    return [
        cast(ReferenceIdentityPayload, reference_identity_to_dict(identity))
        for identity in comparable_reference_identities(dict(ref))
    ]


def _statement_identity_from_comparable_ref(
    ref: dict[str, Any],
) -> ReferenceIdentity | None:
    parsed = parsed_statement_identity(ref)
    parsed_type, parsed_label = parsed if parsed is not None else (None, None)
    statement_type = normalize_type(
        ref.get("parsed_statement_type")
        or ref.get("_parsed_type")
        or parsed_type
        or ref.get("citation_statement_type")
    )
    locator = normalize_reference_label(
        ref.get("target")
        or ref.get("parsed_statement_number")
        or ref.get("_parsed_label")
        or parsed_label
    )
    if not statement_type or not locator:
        return None
    return ReferenceIdentity(
        category="statement",
        signature=f"statement:{statement_type}|{locator}",
        statement_type=statement_type,
        locator=locator,
    )


def comparable_reference_identities(ref: dict[str, Any]) -> list[ReferenceIdentity]:
    expanded_refs = expand_grouped_reference(ref)
    if len(expanded_refs) > 1:
        identities: list[ReferenceIdentity] = []
        for atomic_ref in expanded_refs:
            atomic_copy = dict(atomic_ref)
            if atomic_copy.get("equation_reference") and isinstance(
                atomic_copy.get("target"), str
            ):
                atomic_copy["equation_labels"] = [atomic_copy["target"]]
            identities.extend(comparable_reference_identities(atomic_copy))
        return identities

    semantic_identity = semantic_locator_identity(ref)
    if semantic_identity is not None:
        return [semantic_identity]

    equation_refs = equation_identities(ref)
    if equation_refs:
        return equation_refs

    statement_identity = _statement_identity_from_comparable_ref(ref)
    return [statement_identity] if statement_identity is not None else []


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
    identity_obj: ReferenceIdentity,
    *,
    supplied_signature: str,
    context: str,
) -> ReferenceIdentityPayload:
    expected_signature = identity_obj.signature
    if supplied_signature != expected_signature:
        raise ValueError(
            f"{context} signature must match canonical identity {expected_signature!r}"
        )
    return cast(ReferenceIdentityPayload, reference_identity_to_dict(identity_obj))


def validate_reference_identity_payload(
    identity: Mapping[str, Any],
    *,
    context: str,
) -> ReferenceIdentityPayload:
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
            ReferenceIdentity(
                category=category,
                signature=f"statement:{statement_type}|{locator}",
                statement_type=statement_type,
                locator=locator,
            ),
            supplied_signature=signature,
            context=context,
        )

    if category == "equation":
        locator = _required_non_empty_string(identity, "locator", context=context)
        _absent(identity, "statement_type", context=context)
        _absent(identity, "citation_items", context=context)
        return _validated_identity_dict(
            ReferenceIdentity(
                category=category,
                signature=f"equation:{locator}",
                locator=locator,
            ),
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
        ReferenceIdentity(
            category=category,
            signature=(
                f"semantic_locator:{statement_type}|{locator}|"
                f"{','.join(citation_items)}"
            ),
            statement_type=statement_type,
            locator=locator,
            citation_items=tuple(citation_items),
        ),
        supplied_signature=signature,
        context=context,
    )


def validate_reference_identity_payloads(
    identities: object,
    *,
    context: str,
) -> list[ReferenceIdentityPayload]:
    if not isinstance(identities, list):
        raise ValueError(f"{context} comparison_identities must be a list")

    validated: list[ReferenceIdentityPayload] = []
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


def _optional_string_field(
    ref: Mapping[str, Any],
    field_name: str,
    *,
    context: str,
) -> str | None:
    value = ref.get(field_name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{context} {field_name} must be a string")
    return value


def _optional_bool_field(
    ref: Mapping[str, Any],
    field_name: str,
    *,
    context: str,
) -> bool | None:
    value = ref.get(field_name)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError(f"{context} {field_name} must be a boolean")
    return value


def _optional_string_list_field(
    ref: Mapping[str, Any],
    field_name: str,
    *,
    context: str,
) -> list[str] | None:
    value = ref.get(field_name)
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(f"{context} {field_name} must be a string list")
    for item_index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"{context} {field_name}[{item_index}] must be a non-empty string"
            )
    return list(value)


def _optional_non_empty_string_field(
    ref: Mapping[str, Any],
    field_name: str,
    *,
    context: str,
) -> str | None:
    value = ref.get(field_name)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} {field_name} must be a non-empty string")
    return value


def validate_programmatic_reference_payload(
    ref: Mapping[str, Any],
    *,
    context: str,
) -> ProgrammaticReferencePayload:
    raw = ref.get("raw")
    if not isinstance(raw, str):
        raise ValueError(f"{context} raw must be a string")

    kind = ref.get("kind")
    if not isinstance(kind, str) or kind not in PROGRAMMATIC_REFERENCE_KINDS:
        raise ValueError(
            f"{context} kind must be one of {sorted(PROGRAMMATIC_REFERENCE_KINDS)}"
        )
    kind = cast(ProgrammaticReferenceKind, kind)

    citation = ref.get("citation")
    if citation is not None and not isinstance(citation, str):
        raise ValueError(f"{context} citation must be string|null")

    target = ref.get("target")
    if target is not None and not isinstance(target, str):
        raise ValueError(f"{context} target must be string|null")

    source_field = ref.get("source_field")
    if (
        not isinstance(source_field, str)
        or source_field not in PROGRAMMATIC_REFERENCE_SOURCE_FIELDS
    ):
        raise ValueError(
            f"{context} source_field must be one of "
            f"{sorted(PROGRAMMATIC_REFERENCE_SOURCE_FIELDS)}"
        )
    source_field = cast(ProgrammaticReferenceSourceField, source_field)

    validated: ProgrammaticReferencePayload = {
        "raw": raw,
        "kind": kind,
        "citation": citation,
        "target": target,
        "source_field": source_field,
    }

    confidence_tier = _optional_string_field(ref, "_confidence_tier", context=context)
    if confidence_tier is not None:
        validated["_confidence_tier"] = confidence_tier

    command = _optional_string_field(ref, "_command", context=context)
    if command is not None:
        validated["_command"] = command

    ref_label = _optional_string_field(ref, "_ref_label", context=context)
    if ref_label is not None:
        validated["_ref_label"] = ref_label

    parsed_label = _optional_string_field(ref, "_parsed_label", context=context)
    if parsed_label is not None:
        validated["_parsed_label"] = parsed_label

    parsed_type = _optional_string_field(ref, "_parsed_type", context=context)
    if parsed_type is not None:
        validated["_parsed_type"] = parsed_type

    textual_absolute = _optional_bool_field(ref, "_textual_absolute", context=context)
    if textual_absolute is not None:
        validated["_textual_absolute"] = textual_absolute

    parsed_statement_type = _optional_string_field(
        ref, "parsed_statement_type", context=context
    )
    if parsed_statement_type is not None:
        validated["parsed_statement_type"] = parsed_statement_type

    parsed_statement_number = _optional_string_field(
        ref, "parsed_statement_number", context=context
    )
    if parsed_statement_number is not None:
        validated["parsed_statement_number"] = parsed_statement_number

    citation_item = _optional_non_empty_string_field(
        ref, "_citation_item", context=context
    )
    if citation_item is not None:
        validated["_citation_item"] = citation_item

    citation_items_private = _optional_string_list_field(
        ref, "_citation_items", context=context
    )
    if citation_items_private is not None:
        validated["_citation_items"] = citation_items_private

    citation_items = _optional_string_list_field(ref, "citation_items", context=context)
    if citation_items is not None:
        validated["citation_items"] = citation_items

    citation_locator = _optional_string_field(ref, "citation_locator", context=context)
    if citation_locator is not None:
        validated["citation_locator"] = citation_locator

    citation_statement_name = _optional_string_field(
        ref, "citation_statement_name", context=context
    )
    if citation_statement_name is not None:
        validated["citation_statement_name"] = citation_statement_name

    citation_statement_type = _optional_string_field(
        ref, "citation_statement_type", context=context
    )
    if citation_statement_type is not None:
        validated["citation_statement_type"] = citation_statement_type

    citation_statement_number = _optional_string_field(
        ref, "citation_statement_number", context=context
    )
    if citation_statement_number is not None:
        validated["citation_statement_number"] = citation_statement_number

    citation_reference = _optional_bool_field(
        ref, "citation_reference", context=context
    )
    if citation_reference is not None:
        validated["citation_reference"] = citation_reference

    equation_labels_private = _optional_string_list_field(
        ref, "_equation_labels", context=context
    )
    if equation_labels_private is not None:
        validated["_equation_labels"] = equation_labels_private

    equation_labels = _optional_string_list_field(
        ref, "equation_labels", context=context
    )
    if equation_labels is not None:
        validated["equation_labels"] = equation_labels

    equation_reference = _optional_bool_field(
        ref, "equation_reference", context=context
    )
    if equation_reference is not None:
        validated["equation_reference"] = equation_reference

    if "comparison_identities" in ref:
        identities = ref["comparison_identities"]
        validated["comparison_identities"] = validate_reference_identity_payloads(
            identities,
            context=context,
        )

    return validated


def _structured_comparable_identities(
    ref: Mapping[str, Any],
) -> list[ReferenceIdentityPayload]:
    ref_copy = dict(ref)
    annotate_programmatic_reference_identity(ref_copy)
    identities = to_programmatic_reference_identities(ref_copy)
    if identities:
        return identities
    return []


def _sorted_comparable_entries(
    entries: list[ComparableReferenceEntryPayload],
) -> list[ComparableReferenceEntryPayload]:
    return sorted(
        entries,
        key=lambda item: (
            str(item.get("category") or ""),
            str(item.get("statement_type") or ""),
            str(item.get("locator") or ""),
            str(item.get("raw") or ""),
            str(item.get("source_field") or ""),
        ),
    )


def _comparison_entry(
    *,
    ref: Mapping[str, Any],
    identity: ReferenceIdentityPayload,
    origin: ReferenceOrigin,
) -> ComparableReferenceEntryPayload:
    entry: ComparableReferenceEntryPayload = {
        "origin": origin,
        "raw": str(ref.get("raw") or ""),
        "category": identity["category"],
        "signature": identity["signature"],
        "normalized_identity": identity["signature"].split(":", 1)[1],
    }
    if "statement_type" in identity:
        entry["statement_type"] = identity["statement_type"]
    if "locator" in identity:
        entry["locator"] = identity["locator"]
    if "citation_items" in identity:
        entry["citation_items"] = list(identity["citation_items"])
    if origin == "programmatic" and isinstance(ref.get("source_field"), str):
        entry["source_field"] = ref["source_field"]
    return entry


def to_identity_comparable_entries(
    refs: list[ReferenceIdentityCarrierPayload], *, origin: ReferenceOrigin
) -> list[ComparableReferenceEntryPayload]:
    entries: list[ComparableReferenceEntryPayload] = []
    for ref_index, ref in enumerate(refs):
        identities = validate_reference_identity_payloads(
            ref["comparison_identities"],
            context=f"{origin} reference {ref_index}",
        )
        for identity in identities:
            entries.append(_comparison_entry(ref=ref, identity=identity, origin=origin))
    return _sorted_comparable_entries(entries)


def to_structured_comparable_entries(
    refs: list[Mapping[str, Any]],
) -> list[ComparableReferenceEntryPayload]:
    entries: list[ComparableReferenceEntryPayload] = []
    for ref in refs:
        for identity in _structured_comparable_identities(ref):
            entries.append(
                _comparison_entry(ref=ref, identity=identity, origin="structured")
            )
    return _sorted_comparable_entries(entries)


def _has_non_empty_string(payload: Mapping[str, Any], field_name: str) -> bool:
    value = payload.get(field_name)
    return isinstance(value, str) and bool(value.strip())


def _valid_reference_target_index(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _structured_non_comparable_state(
    ref: Mapping[str, Any],
) -> StructuredReferenceValidationState | None:
    if not _has_non_empty_string(ref, "raw"):
        return None

    status = ref.get("resolution_status")
    analysis_status = ref.get("analysis_status")
    has_no_target = (
        ref.get("target_collection") is None and ref.get("target_index") is None
    )
    if status == "unlinked" and has_no_target:
        return "unlinked"
    if status == "out_of_scope" and has_no_target:
        return "out_of_scope"

    if analysis_status == "failure" and has_no_target:
        return "analysis_failure"

    if status == "citation" or analysis_status == "citation":
        citation_items = ref.get("citation_items")
        if (
            has_no_target
            and ref.get("citation_reference") is True
            and isinstance(citation_items, list)
            and any(isinstance(item, str) and item.strip() for item in citation_items)
        ):
            return "citation"
        return None

    if (
        status == "linked"
        and ref.get("target_collection") == "ref_objects"
        and _valid_reference_target_index(ref.get("target_index"))
    ):
        return "linked_ref_object"

    return None


def validate_structured_reference_for_audit(
    ref: Mapping[str, Any],
    *,
    context: str,
) -> StructuredReferenceValidationPayload:
    ref_copy = dict(
        validate_structured_reference_fields(ref, context=context, mode="audit")
    )
    if "comparison_identities" in ref_copy:
        identities = validate_reference_identity_payloads(
            ref_copy["comparison_identities"],
            context=context,
        )
    else:
        identities = _structured_comparable_identities(ref_copy)
    entries = [
        _comparison_entry(ref=ref_copy, identity=identity, origin="structured")
        for identity in identities
    ]
    if entries:
        return {
            "reference": ref_copy,
            "comparable_entries": _sorted_comparable_entries(entries),
            "state": "comparable",
        }

    state = _structured_non_comparable_state(ref_copy)
    if state is not None:
        return {
            "reference": ref_copy,
            "comparable_entries": [],
            "state": state,
        }

    raise ValueError(
        f"{context} must carry a valid structured reference identity or an "
        "explicit non-comparable resolution state"
    )


def validate_structured_references_for_audit(
    refs: list[Mapping[str, Any]],
    *,
    context: str,
) -> list[StructuredReferenceValidationPayload]:
    return [
        validate_structured_reference_for_audit(
            ref,
            context=f"{context}[{ref_index}]",
        )
        for ref_index, ref in enumerate(refs)
    ]


def structured_comparable_entries_from_validations(
    validations: list[StructuredReferenceValidationPayload],
) -> list[ComparableReferenceEntryPayload]:
    entries: list[ComparableReferenceEntryPayload] = []
    for validation in validations:
        entries.extend(validation["comparable_entries"])
    return _sorted_comparable_entries(entries)


def to_programmatic_comparable_entries(
    refs: list[ProgrammaticReferencePayload],
) -> list[ComparableReferenceEntryPayload]:
    carriers: list[ReferenceIdentityCarrierPayload] = []
    for ref_index, ref in enumerate(refs):
        ref_payload = validate_programmatic_reference_payload(
            ref,
            context=f"programmatic reference {ref_index}",
        )
        identities = ref_payload.get("comparison_identities")
        if identities is None:
            identity_ref = dict(ref_payload)
            annotate_programmatic_reference_identity(identity_ref)
            identities = to_programmatic_reference_identities(identity_ref)
        carriers.append(
            {
                "raw": ref_payload["raw"],
                "comparison_identities": identities,
                "source_field": ref_payload["source_field"],
            }
        )
    return to_identity_comparable_entries(carriers, origin="programmatic")


def expand_comparable_entries(
    refs: list[Mapping[str, Any]], *, origin: ReferenceOrigin
) -> list[ComparableReferenceEntryPayload]:
    if origin == "structured":
        return to_structured_comparable_entries(refs)
    return to_programmatic_comparable_entries(
        [cast(ProgrammaticReferencePayload, ref) for ref in refs]
    )


def build_mismatch_record(
    *,
    issue_type: str,
    structured_entry: ComparableReferenceEntryPayload | None,
    programmatic_entry: ComparableReferenceEntryPayload | None,
    match_confidence: str | None = None,
    match_score: dict[str, Any] | None = None,
    structured_best_alternative_margin: float | None = None,
    programmatic_best_alternative_margin: float | None = None,
) -> ReferenceMismatchRecordPayload:
    record: ReferenceMismatchRecordPayload = {
        "issue_type": issue_type,
        "structured_raw": structured_entry.get("raw")
        if structured_entry is not None
        else None,
        "programmatic_raw": programmatic_entry.get("raw")
        if programmatic_entry is not None
        else None,
        "structured_identity": structured_entry.get("signature")
        if structured_entry is not None
        else None,
        "programmatic_identity": programmatic_entry.get("signature")
        if programmatic_entry is not None
        else None,
    }
    if match_confidence is not None:
        record["match_confidence"] = match_confidence
    if match_score is not None:
        record["match_score"] = match_score
    if structured_best_alternative_margin is not None:
        record["structured_best_alternative_margin"] = round(
            structured_best_alternative_margin, 4
        )
    if programmatic_best_alternative_margin is not None:
        record["programmatic_best_alternative_margin"] = round(
            programmatic_best_alternative_margin, 4
        )
    return record


__all__ = [
    "ComparableReferenceEntryPayload",
    "PROGRAMMATIC_REFERENCE_KINDS",
    "PROGRAMMATIC_REFERENCE_SOURCE_FIELDS",
    "ProgrammaticReferencePayload",
    "ProgrammaticReferenceKind",
    "ProgrammaticReferenceSourceField",
    "REFERENCE_IDENTITY_CATEGORIES",
    "ReferenceIdentityCarrierPayload",
    "ReferenceIdentityPayload",
    "ReferenceMismatchRecordPayload",
    "ReferenceOrigin",
    "StructuredReferenceValidationPayload",
    "StructuredReferenceValidationState",
    "annotate_programmatic_reference_identity",
    "build_mismatch_record",
    "expand_comparable_entries",
    "structured_comparable_entries_from_validations",
    "to_identity_comparable_entries",
    "to_programmatic_comparable_entries",
    "to_programmatic_reference_identities",
    "to_structured_comparable_entries",
    "validate_programmatic_reference_payload",
    "validate_reference_identity_payload",
    "validate_reference_identity_payloads",
    "validate_structured_reference_for_audit",
    "validate_structured_references_for_audit",
]
