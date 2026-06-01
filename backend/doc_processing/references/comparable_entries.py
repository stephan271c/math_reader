from __future__ import annotations

from typing import Any

from doc_processing.references.identity import (
    comparable_reference_identities,
    parsed_statement_identity,
    reference_identity_to_dict,
)


def _annotate_programmatic_reference_identity(ref_copy: dict[str, Any]) -> None:
    parsed = parsed_statement_identity(ref_copy)
    if parsed is not None:
        parsed_type, parsed_number = parsed
        ref_copy["parsed_statement_type"] = parsed_type
        ref_copy["parsed_statement_number"] = parsed_number


def _ref_programmatic_identities(ref: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        reference_identity_to_dict(identity)
        for identity in comparable_reference_identities(ref)
    ]


def _structured_comparable_identities(ref: dict[str, Any]) -> list[dict[str, Any]]:
    ref_copy = dict(ref)
    _annotate_programmatic_reference_identity(ref_copy)
    identities = _ref_programmatic_identities(ref_copy)
    if identities:
        return identities
    return []


def _comparison_entry(
    *,
    ref: dict[str, Any],
    identity: dict[str, Any],
    origin: str,
) -> dict[str, Any]:
    entry = {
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


def _expand_comparable_entries(
    refs: list[dict[str, Any]], *, origin: str
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for ref in refs:
        identities = (
            ref.get("comparison_identities")
            if isinstance(ref.get("comparison_identities"), list)
            else _structured_comparable_identities(ref)
        )
        if not isinstance(identities, list):
            continue
        for identity in identities:
            if (
                not isinstance(identity, dict)
                or "signature" not in identity
                or "category" not in identity
            ):
                continue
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


def _mismatch_record(
    *,
    issue_type: str,
    structured_entry: dict[str, Any] | None,
    programmatic_entry: dict[str, Any] | None,
    match_confidence: str | None = None,
    match_score: dict[str, Any] | None = None,
    structured_best_alternative_margin: float | None = None,
    programmatic_best_alternative_margin: float | None = None,
) -> dict[str, Any]:
    record = {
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
