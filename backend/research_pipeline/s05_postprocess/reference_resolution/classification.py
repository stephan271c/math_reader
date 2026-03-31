from __future__ import annotations

import re
from typing import Any

from backend.latex_utils.aliases import ABSOLUTE_TYPE_GROUP
from backend.latex_utils.citation_parsing import (
    extract_citation_items,
    extract_citation_token,
    extract_locator_from_citation_group,
    parse_citation_groups,
    should_skip_semantic_citation_parse,
)
from backend.latex_utils.normalization import (
    normalize_reference_label_canonical as normalize_reference_label,
    normalize_type,
)
from backend.latex_utils.reference_parsing import parse_absolute_reference, parse_equation_labels

TYPE_KEYWORD_RE = re.compile(rf"\b(?P<type>{ABSOLUTE_TYPE_GROUP})\b", re.IGNORECASE)


def _parse_citation_statement_name(raw_text: str) -> str | None:
    match = re.search(
        rf"(?P<name>[A-Za-z][A-Za-z0-9'’\-\s]{{1,120}}\b(?:{ABSOLUTE_TYPE_GROUP}))\s*\[[^\]]+\]",
        raw_text,
        re.IGNORECASE,
    )
    if not match:
        return None
    name = re.sub(r"\s+", " ", match.group("name")).strip(" ,;:.")
    if len(name.split()) < 2:
        return None
    return name


def _parse_citation_statement_details(
    raw_text: Any,
    citation_token: str | None,
    citation_groups: list[dict[str, Any]],
) -> dict[str, str]:
    details: dict[str, str] = {}
    if not isinstance(raw_text, str) or not citation_token:
        return details

    cited_type, cited_number = parse_absolute_reference(
        raw_text,
        normalize_type_fn=normalize_type,
        normalize_reference_label_fn=normalize_reference_label,
    )
    if (
        cited_type
        and cited_number
        and not should_skip_semantic_citation_parse(raw_text, citation_token, cited_number)
    ):
        details["citation_statement_type"] = cited_type
        details["citation_statement_number"] = cited_number

    if "citation_statement_number" not in details:
        first_type = TYPE_KEYWORD_RE.search(raw_text)
        if first_type and citation_groups:
            locator = extract_locator_from_citation_group(citation_groups[0])
            if locator:
                details["citation_statement_type"] = normalize_type(first_type.group("type")) or first_type.group(
                    "type"
                ).lower()
                details["citation_statement_number"] = locator
                details["citation_locator"] = locator
    else:
        details["citation_locator"] = details["citation_statement_number"]

    if "citation_statement_type" in details:
        statement_name = _parse_citation_statement_name(raw_text)
        if statement_name:
            details["citation_statement_name"] = statement_name

    return details


def _merge_citation_items(
    existing: list[str],
    from_groups: list[dict[str, Any]],
    raw_text: Any,
    citation_value: Any,
) -> list[str]:
    items: list[str] = []
    seen: set[str] = set()
    for raw_item in existing:
        item = raw_item.strip()
        if item and item not in seen:
            seen.add(item)
            items.append(item)

    for group in from_groups:
        for raw_item in group.get("citation_items", []):
            item = str(raw_item).strip()
            if item and item not in seen:
                seen.add(item)
                items.append(item)

    for token in extract_citation_items(raw_text, citation_value):
        if token not in seen:
            seen.add(token)
            items.append(token)
    return items


def enrich_reference_classification(ref_copy: dict[str, Any]) -> None:
    raw_text = ref_copy.get("group_member_raw") or ref_copy.get("raw")

    equation_labels = parse_equation_labels(
        raw_text,
        normalize_reference_label_fn=normalize_reference_label,
    )
    if equation_labels:
        ref_copy["equation_reference"] = True
        ref_copy["equation_labels"] = equation_labels

    citation_groups = parse_citation_groups(raw_text)
    existing_items: list[str] = []
    if isinstance(ref_copy.get("derived_citation_item"), str) and ref_copy["derived_citation_item"].strip():
        existing_items.append(ref_copy["derived_citation_item"].strip())
    elif isinstance(ref_copy.get("citation_items"), list):
        existing_items = [str(item) for item in ref_copy["citation_items"] if str(item).strip()]
    else:
        existing_items = extract_citation_items(raw_text)

    citation_items = _merge_citation_items(existing_items, citation_groups, raw_text, ref_copy.get("citation"))
    if citation_items:
        ref_copy["citation_reference"] = True
        ref_copy["citation_items"] = citation_items

    citation_token = extract_citation_token(raw_text, ref_copy.get("citation"))
    if citation_token and "citation" not in ref_copy:
        ref_copy["citation"] = citation_token
    details = _parse_citation_statement_details(raw_text, citation_token, citation_groups)
    for key, value in details.items():
        ref_copy[key] = value


def _should_expand_multi_citation(raw_text: Any) -> bool:
    if not isinstance(raw_text, str):
        return False
    if len(parse_citation_groups(raw_text)) < 2:
        return False
    residue = re.sub(r"\[[^\]]+\]", " ", raw_text)
    residue = residue.strip()
    if not residue:
        return True
    return bool(re.fullmatch(r"(?:[\s,;:/&\-]|and)+", residue, re.IGNORECASE))


def expand_reference_variants(ref: dict[str, Any]) -> list[dict[str, Any]]:
    raw_text = ref.get("raw")
    if not _should_expand_multi_citation(raw_text):
        return [ref]

    groups = parse_citation_groups(raw_text)
    expanded: list[dict[str, Any]] = []
    for group in groups:
        citation_items = [item for item in group.get("citation_items", []) if str(item).strip()]
        if not citation_items:
            continue
        derived = dict(ref)
        derived["derived_from_raw"] = True
        derived["derived_citation_item"] = citation_items[0]
        derived["citation"] = f"[{group['payload']}]"
        derived["citation_items"] = citation_items
        expanded.append(derived)

    return expanded if expanded else [ref]


def _is_success_reference(ref_copy: dict[str, Any]) -> bool:
    if isinstance(ref_copy.get("resolved_index"), int):
        return True
    if isinstance(ref_copy.get("resolved_indices"), list) and ref_copy["resolved_indices"]:
        return True
    equation_link = ref_copy.get("equation_link")
    if isinstance(equation_link, dict):
        if equation_link.get("status") in {"linked_statement", "linked_bbox_only"}:
            return True
    return False


def _is_citation_reference(ref_copy: dict[str, Any]) -> bool:
    if ref_copy.get("citation_reference"):
        return True
    citation_items = ref_copy.get("citation_items")
    if isinstance(citation_items, list) and citation_items:
        return True
    if isinstance(ref_copy.get("citation_statement_type"), str) and isinstance(
        ref_copy.get("citation_statement_number"), str
    ):
        return True
    return False


def assign_analysis_status(ref_copy: dict[str, Any]) -> str:
    if _is_success_reference(ref_copy):
        status = "success"
    elif _is_citation_reference(ref_copy):
        status = "citation"
    else:
        status = "failure"
    ref_copy["analysis_status"] = status
    return status
