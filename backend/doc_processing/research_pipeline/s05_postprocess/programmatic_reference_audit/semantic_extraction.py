"""Extract text-surface references used by the programmatic audit.

This module does not try to reproduce the resolver. It builds a conservative
comparison set from statement/proof text, including semantic citation locators
only when the surrounding text supplies a statement type and local-looking
citation item.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, cast

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical as normalize_reference_label,
    normalize_type,
)
from doc_processing.latex_utils.references.parsing import (
    BRACKET_GROUP_RE,
    extract_citation_token,
    parse_citation_groups,
)
from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.latex_utils.references.semantics import (
    enrich_reference_classification,
    merge_citation_items,
    parse_citation_statement_details,
)
from doc_processing.latex_utils.statements.types import ABSOLUTE_TYPE_GROUP
from doc_processing.tex_source.latex_utils.references.mentions import (
    TEXTUAL_LABEL_TOKEN,
)
from ..reference_mentions import extract_references_from_text
from .comparable_entries import (
    PROGRAMMATIC_REFERENCE_KINDS,
    ProgrammaticReferencePayload,
    ReferenceIdentityPayload,
    annotate_programmatic_reference_identity,
    to_programmatic_reference_identities,
    validate_programmatic_reference_payload,
)

TYPE_TRAILING_SEGMENT_RE = re.compile(
    rf"(?P<segment>(?:[A-Za-z][A-Za-z0-9'’\-]+\s+){{0,6}}(?:{ABSOLUTE_TYPE_GROUP}))\s*$",
    re.IGNORECASE,
)
PRE_BRACKET_TYPED_LOCATOR_RE = re.compile(
    rf"(?P<segment>"
    rf"(?:[A-Za-z][A-Za-z0-9'’\-]+\s+){{0,6}}"
    rf"(?:{ABSOLUTE_TYPE_GROUP})"
    r"\.?"
    r"(?:\s+(?:no\.?|number))?"
    r"\s*[:#]?\s*"
    r"[\(\[]?\s*"
    rf"{TEXTUAL_LABEL_TOKEN}"
    r"\s*[\)\]]?"
    r"(?:\s+(?:in|of|from))?"
    r")\s*$",
    re.IGNORECASE,
)
LEADING_SEMANTIC_CONTEXT_RE = re.compile(
    r"^(?:by|see|cf\.?|compare|from|in|via)\s+", re.IGNORECASE
)
PROGRAMMATIC_REFERENCE_POLICY = ReferencePolicy(
    profile="gold", textual_absolute_mode="guarded"
)


def _as_programmatic_reference_payload(
    ref: Mapping[str, Any],
) -> ProgrammaticReferencePayload | None:
    if not {"raw", "kind", "citation", "target", "source_field"} <= set(ref):
        return None
    if not isinstance(ref.get("raw"), str):
        return None
    if ref.get("kind") not in PROGRAMMATIC_REFERENCE_KINDS:
        return None
    if ref.get("citation") is not None and not isinstance(ref.get("citation"), str):
        return None
    if ref.get("target") is not None and not isinstance(ref.get("target"), str):
        return None
    if not isinstance(ref.get("source_field"), str):
        return None

    try:
        return validate_programmatic_reference_payload(
            ref,
            context="programmatic reference",
        )
    except ValueError:
        return None


def _semantic_prefix_window(
    text: str, bracket_start: int, *, max_window: int = 120
) -> str:
    return text[max(0, bracket_start - max_window) : bracket_start]


def _citation_item_looks_local(token: str) -> bool:
    stripped = token.strip()
    if not stripped:
        return False
    if stripped.isdigit():
        return True
    if any(char.isdigit() for char in stripped):
        return True
    if any(char.isupper() for char in stripped):
        return True
    return "-" in stripped or ":" in stripped


def _semantic_citation_items_are_valid(citation_items: list[str]) -> bool:
    return bool(citation_items) and all(
        _citation_item_looks_local(item) for item in citation_items
    )


def _build_semantic_candidate_raw(text: str, match: re.Match[str]) -> str | None:
    bracket_text = match.group(0).strip()
    if not bracket_text:
        return None

    bracket_groups = parse_citation_groups(bracket_text)
    prefix = _semantic_prefix_window(text, match.start()).rstrip()

    if bracket_groups and bracket_groups[0].get("locator_text"):
        type_matches = list(TYPE_TRAILING_SEGMENT_RE.finditer(prefix))
        type_match = type_matches[-1] if type_matches else None
        if type_match is not None:
            segment = LEADING_SEMANTIC_CONTEXT_RE.sub(
                "", type_match.group("segment")
            ).strip(" ,;:.")
            if segment:
                return f"{segment} {bracket_text}".strip()
        return bracket_text

    typed_locator_matches = list(PRE_BRACKET_TYPED_LOCATOR_RE.finditer(prefix))
    typed_locator_match = typed_locator_matches[-1] if typed_locator_matches else None
    if typed_locator_match is None:
        return None

    segment = LEADING_SEMANTIC_CONTEXT_RE.sub(
        "", typed_locator_match.group("segment")
    ).strip(" ,;:.")
    if not segment:
        return None
    return f"{segment} {bracket_text}".strip()


def _extract_semantic_locator_references_from_text(text: str) -> list[dict[str, Any]]:
    """Extract citation-backed semantic locators that can become audit identities."""
    if not isinstance(text, str) or not text.strip():
        return []

    refs: list[dict[str, Any]] = []
    seen: set[tuple[str, str | None]] = set()
    for match in BRACKET_GROUP_RE.finditer(text):
        raw = _build_semantic_candidate_raw(text, match)
        if not isinstance(raw, str) or not raw:
            continue

        citation_groups = parse_citation_groups(raw)
        citation_token = extract_citation_token(raw, None)
        details = parse_citation_statement_details(raw, citation_token, citation_groups)
        citation_items = merge_citation_items([], citation_groups, raw, citation_token)
        if (
            "citation_statement_type" not in details
            or "citation_statement_number" not in details
            or not _semantic_citation_items_are_valid(citation_items)
        ):
            continue

        dedupe_key = (raw, citation_token)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        refs.append(
            {
                "raw": raw,
                "kind": "semantic",
                "citation": citation_token,
                "target": None,
            }
        )

    return refs


def _statement_self_identity(statement: dict[str, Any]) -> tuple[str | None, set[str]]:
    own_type = normalize_type(statement.get("type"))
    own_labels = {
        normalize_reference_label(statement.get("author_label")),
        normalize_reference_label(statement.get("system_number")),
    }
    own_labels.discard(None)
    return own_type, {label for label in own_labels if label}


def _statement_self_equations(statement: dict[str, Any]) -> set[str]:
    labels: set[str] = set()
    equations = statement.get("equations")
    if not isinstance(equations, list):
        return labels
    for item in equations:
        normalized = normalize_reference_label(item)
        if normalized:
            labels.add(normalized)
    return labels


def _located_extracted_references(
    text: str,
    extracted_refs: list[dict[str, Any]],
) -> list[tuple[int, int, dict[str, Any]]]:
    """Locate repeated raw mentions without collapsing equal surface strings."""
    raw_occurrences: dict[str, list[int]] = {}
    raw_cursors: dict[str, int] = {}
    located: list[tuple[int, int, dict[str, Any]]] = []
    for construction_index, raw_ref in enumerate(extracted_refs):
        raw = raw_ref.get("raw")
        if not isinstance(raw, str) or not raw:
            located.append(
                (len(text) + construction_index, construction_index, raw_ref)
            )
            continue
        if raw not in raw_occurrences:
            raw_occurrences[raw] = [
                match.start() for match in re.finditer(re.escape(raw), text)
            ]
        occurrence = raw_cursors.get(raw, 0)
        positions = raw_occurrences[raw]
        position = (
            positions[min(occurrence, len(positions) - 1)]
            if positions
            else len(text) + construction_index
        )
        raw_cursors[raw] = occurrence + 1
        located.append((position, construction_index, raw_ref))
    return sorted(located)


def _extract_programmatic_references(
    statement: dict[str, Any],
    *,
    preserve_occurrences: bool,
) -> list[ProgrammaticReferencePayload] | list[dict[str, Any]]:
    own_type, own_labels = _statement_self_identity(statement)
    own_equations = _statement_self_equations(statement)

    refs: list[ProgrammaticReferencePayload] | list[dict[str, Any]] = []
    seen: set[tuple[object, ...]] = set()
    for source_field in ("statement", "proof"):
        text = statement.get(source_field)
        if not isinstance(text, str) or not text.strip():
            continue

        extracted_refs = extract_references_from_text(
            text, reference_policy=PROGRAMMATIC_REFERENCE_POLICY
        )
        extracted_refs.extend(_extract_semantic_locator_references_from_text(text))

        located_refs = (
            _located_extracted_references(text, extracted_refs)
            if preserve_occurrences
            else [
                (construction_index, construction_index, raw_ref)
                for construction_index, raw_ref in enumerate(extracted_refs)
            ]
        )
        for source_position, _construction_index, raw_ref in located_refs:
            if not isinstance(raw_ref, dict):
                continue

            ref_copy = dict(raw_ref)
            ref_copy["source_field"] = source_field
            ref_copy.setdefault("citation", None)
            ref_copy.setdefault("target", None)
            enrich_reference_classification(ref_copy)
            annotate_programmatic_reference_identity(ref_copy)
            identities = to_programmatic_reference_identities(ref_copy)

            filtered_identities: list[ReferenceIdentityPayload] = []
            for identity in identities:
                category = identity.get("category")
                if (
                    category == "statement"
                    and not ref_copy.get("citation_items")
                    and identity.get("statement_type") == own_type
                    and identity.get("locator") in own_labels
                ):
                    continue
                if category == "equation" and identity.get("locator") in own_equations:
                    continue
                filtered_identities.append(identity)

            if identities and not filtered_identities:
                continue

            if filtered_identities:
                ref_copy["comparison_identities"] = filtered_identities

            legacy_dedupe_key: tuple[object, ...] = (
                str(ref_copy.get("kind") or ""),
                str(ref_copy.get("raw") or ""),
                ref_copy.get("citation")
                if isinstance(ref_copy.get("citation"), str)
                else None,
                source_field,
            )
            dedupe_key = (
                (*legacy_dedupe_key, source_position)
                if preserve_occurrences
                else legacy_dedupe_key
            )
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            programmatic_ref = _as_programmatic_reference_payload(ref_copy)
            if programmatic_ref is not None:
                if preserve_occurrences:
                    relation_ref = dict(programmatic_ref)
                    relation_ref["_relation_source_position"] = source_position
                    cast_refs = cast(list[dict[str, Any]], refs)
                    cast_refs.append(relation_ref)
                else:
                    cast_refs = cast(list[ProgrammaticReferencePayload], refs)
                    cast_refs.append(programmatic_ref)

    return refs


def extract_programmatic_references(
    statement: dict[str, Any],
) -> list[ProgrammaticReferencePayload]:
    """Extract the frozen legacy audit payload while dropping self references."""
    return cast(
        list[ProgrammaticReferencePayload],
        _extract_programmatic_references(statement, preserve_occurrences=False),
    )


def extract_programmatic_references_for_relation_audit(
    statement: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract V2 inputs with field-local source positions and duplicate mentions."""
    return cast(
        list[dict[str, Any]],
        _extract_programmatic_references(statement, preserve_occurrences=True),
    )


__all__ = [
    "extract_programmatic_references",
    "extract_programmatic_references_for_relation_audit",
]
