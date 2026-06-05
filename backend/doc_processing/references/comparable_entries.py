from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, Required, TypedDict, cast

from doc_processing.references.identity import (
    comparable_reference_identities,
    parsed_statement_identity,
    reference_identity_to_dict,
)


ReferenceOrigin = Literal["structured", "programmatic"]


class ReferenceIdentityPayload(TypedDict, total=False):
    category: Required[str]
    signature: Required[str]
    statement_type: str
    locator: str
    citation_items: list[str]


class ProgrammaticReferencePayload(TypedDict, total=False):
    raw: Required[str]
    kind: Required[str]
    citation: Required[str | None]
    target: Required[str | None]
    source_field: Required[str]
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
        reference_identity_to_dict(identity)
        for identity in comparable_reference_identities(dict(ref))
    ]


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
    if not isinstance(category, str) or not category:
        raise ValueError(f"{context} category must be a non-empty string")

    signature = identity.get("signature")
    if (
        not isinstance(signature, str)
        or ":" not in signature
        or not signature.split(":", 1)[1]
    ):
        raise ValueError(
            f"{context} signature must be a string containing a normalized identity"
        )

    validated: ReferenceIdentityPayload = {
        "category": category,
        "signature": signature,
    }

    statement_type = identity.get("statement_type")
    if statement_type is not None:
        if not isinstance(statement_type, str):
            raise ValueError(f"{context} statement_type must be a string")
        validated["statement_type"] = statement_type

    locator = identity.get("locator")
    if locator is not None:
        if not isinstance(locator, str):
            raise ValueError(f"{context} locator must be a string")
        validated["locator"] = locator

    citation_items = identity.get("citation_items")
    if citation_items is not None:
        if not isinstance(citation_items, list) or not all(
            isinstance(item, str) for item in citation_items
        ):
            raise ValueError(f"{context} citation_items must be a string list")
        validated["citation_items"] = list(citation_items)

    return validated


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
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{context} {field_name} must be a string list")
    return list(value)


def validate_programmatic_reference_payload(
    ref: Mapping[str, Any],
    *,
    context: str,
) -> ProgrammaticReferencePayload:
    raw = ref.get("raw")
    if not isinstance(raw, str):
        raise ValueError(f"{context} raw must be a string")

    kind = ref.get("kind")
    if not isinstance(kind, str):
        raise ValueError(f"{context} kind must be a string")

    citation = ref.get("citation")
    if citation is not None and not isinstance(citation, str):
        raise ValueError(f"{context} citation must be string|null")

    target = ref.get("target")
    if target is not None and not isinstance(target, str):
        raise ValueError(f"{context} target must be string|null")

    source_field = ref.get("source_field")
    if not isinstance(source_field, str):
        raise ValueError(f"{context} source_field must be a string")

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

    citation_item = _optional_string_field(ref, "_citation_item", context=context)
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

    identities = ref.get("comparison_identities")
    if identities is not None:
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


def to_comparable_entries(
    refs: list[Mapping[str, Any]], *, origin: ReferenceOrigin
) -> list[ComparableReferenceEntryPayload]:
    if origin == "structured":
        return to_structured_comparable_entries(refs)
    return to_programmatic_comparable_entries(
        cast(list[ProgrammaticReferencePayload], refs)
    )


def to_identity_comparable_entries(
    refs: list[ReferenceIdentityCarrierPayload], *, origin: ReferenceOrigin
) -> list[ComparableReferenceEntryPayload]:
    entries: list[ComparableReferenceEntryPayload] = []
    for ref in refs:
        for identity in ref["comparison_identities"]:
            entries.append(_comparison_entry(ref=ref, identity=identity, origin=origin))
    entries.sort(
        key=lambda item: (
            str(item.get("category") or ""),
            str(item.get("statement_type") or ""),
            str(item.get("locator") or ""),
            str(item.get("raw") or ""),
            str(item.get("source_field") or ""),
        )
    )
    return entries


def to_structured_comparable_entries(
    refs: list[Mapping[str, Any]],
) -> list[ComparableReferenceEntryPayload]:
    entries: list[ComparableReferenceEntryPayload] = []
    for ref in refs:
        for identity in _structured_comparable_identities(ref):
            entries.append(
                _comparison_entry(ref=ref, identity=identity, origin="structured")
            )
    entries.sort(
        key=lambda item: (
            str(item.get("category") or ""),
            str(item.get("statement_type") or ""),
            str(item.get("locator") or ""),
            str(item.get("raw") or ""),
            str(item.get("source_field") or ""),
        )
    )
    return entries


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
            continue
        carriers.append(
            {
                "raw": ref_payload["raw"],
                "comparison_identities": ref_payload["comparison_identities"],
                **(
                    {"source_field": ref_payload["source_field"]}
                    if isinstance(ref_payload.get("source_field"), str)
                    else {}
                ),
            }
        )
    return to_identity_comparable_entries(carriers, origin="programmatic")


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


_annotate_programmatic_reference_identity = annotate_programmatic_reference_identity
_ref_programmatic_identities = to_programmatic_reference_identities
_expand_comparable_entries = to_comparable_entries
_mismatch_record = build_mismatch_record


__all__ = [
    "ComparableReferenceEntryPayload",
    "ProgrammaticReferencePayload",
    "ReferenceIdentityCarrierPayload",
    "ReferenceIdentityPayload",
    "ReferenceMismatchRecordPayload",
    "ReferenceOrigin",
    "annotate_programmatic_reference_identity",
    "build_mismatch_record",
    "to_comparable_entries",
    "to_identity_comparable_entries",
    "to_programmatic_comparable_entries",
    "to_programmatic_reference_identities",
    "to_structured_comparable_entries",
    "validate_programmatic_reference_payload",
    "validate_reference_identity_payload",
    "validate_reference_identity_payloads",
]
