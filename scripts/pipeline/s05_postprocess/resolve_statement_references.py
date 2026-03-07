#!/usr/bin/env python3
"""
Resolve statement references across GLM-5 part JSON files.

This script loads one paper's ``*_part_*.json`` files from an ``llm_output/GLM-5``
directory, flattens statement entries into a single global index, and enriches:
1. absolute references with resolved local target indexes when typed matches exist
2. citation-style semantic references with parsed cited statement type/number
3. equation references using bbox tags and fuzzy statement alignment
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from rapidfuzz import fuzz

from latex_utils.aliases import ABSOLUTE_TYPE_GROUP
from latex_utils.citation_parsing import (
    extract_citation_items,
    extract_citation_token,
    extract_locator_from_citation_group,
    parse_assumption_labels,
    parse_citation_groups,
    parse_pure_citation,
    should_skip_semantic_citation_parse,
)
from latex_utils.normalization import (
    normalize_label_canonical as normalize_label,
    normalize_reference_label_canonical as normalize_reference_label,
    normalize_type,
)
from latex_utils.reference_parsing import parse_absolute_reference, parse_equation_labels, parse_sub_locator
from scripts.pipeline.s02_tex_extract.latex_parser.policy import ReferencePolicy
from scripts.pipeline.s02_tex_extract.latex_parser.reference_extraction import extract_references_from_text
from statement_verifier.normalize import normalize_statement_text
from statement_verifier.scoring import score_statements

logger = logging.getLogger(__name__)

RESOLVABLE_TYPE_CANONICAL = {
    "definition",
    "notation",
    "assumption",
    "algorithm",
    "example",
    "exercise",
    "problem",
    "remark",
    "observation",
    "lemma",
    "proposition",
    "theorem",
    "corollary",
    "conjecture",
    "claim",
}

PART_PATTERN = "*_part_*.json"
TAG_RE = re.compile(r"\\tag\s*\{([^}]+)\}")
PAREN_BBOX_EQ_RE = re.compile(r"\(\s*([A-Za-z]?\d+(?:\.\d+)+)\s*\)")
TYPE_KEYWORD_RE = re.compile(rf"\b(?P<type>{ABSOLUTE_TYPE_GROUP})\b", re.IGNORECASE)
MATHY_CONTENT_RE = re.compile(
    r"(?:\\tag\s*\{|\\begin\{|\\frac|\\sum|\\int|\\left|\\right|\$\$|[=+\-*/^_])",
    re.IGNORECASE,
)
BRACKET_GROUP_RE = re.compile(r"\[[^\]]+\]")

ANCHOR_TOKEN_SET_MIN = 88.0
ANCHOR_PARTIAL_MIN = 92.0
ANCHOR_FALLBACK_COMPOSITE_MIN = 70.0
ASSOC_TOKEN_SET_MIN = 72.0
ASSOC_PARTIAL_MIN = 86.0
ASSOC_COMPOSITE_MIN = 75.0
RESOLUTION_MARGIN_MIN = 15.0
RESOLUTION_HIGH_CONFIDENCE_SCORE = 135.0
RESOLUTION_HIGH_CONFIDENCE_MARGIN = 25.0
PROGRAMMATIC_REFERENCE_POLICY = ReferencePolicy(profile="gold", textual_absolute_mode="guarded")
REF_MATCH_AMBIG_MIN_COMPOSITE = 78.0
REF_MATCH_AMBIG_MIN_EDIT = 72.0
REF_MATCH_HIGH_MIN_COMPOSITE = 88.0
REF_MATCH_HIGH_MIN_EDIT = 82.0
REF_MATCH_MARGIN_MIN = 8.0


@dataclass(slots=True)
class CandidateResolutionDecision:
    chosen_index: int | None
    reason: str
    confidence: str
    candidate_resolutions: list[dict[str, Any]]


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

    # Support forms like "Pila-Wilkie counting theorem [Pil11, 3.6]".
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
    raw_text = ref_copy.get("raw")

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


def _semantic_candidate_start(text: str, bracket_start: int, *, max_window: int = 180) -> int:
    window_start = max(0, bracket_start - max_window)
    prefix = text[window_start:bracket_start]
    boundary_matches = list(re.finditer(r"(?:\n\s*\n|[.!?;:]\s+)", prefix))
    if not boundary_matches:
        return window_start
    return window_start + boundary_matches[-1].end()


def _extract_semantic_locator_references_from_text(text: str) -> list[dict[str, Any]]:
    if not isinstance(text, str) or not text.strip():
        return []

    refs: list[dict[str, Any]] = []
    seen: set[tuple[str, str | None]] = set()
    for match in BRACKET_GROUP_RE.finditer(text):
        start = _semantic_candidate_start(text, match.start())
        raw = text[start : match.end()].strip(" \t\n,;:.")
        if not raw:
            continue

        citation_groups = parse_citation_groups(raw)
        citation_token = extract_citation_token(raw, None)
        details = _parse_citation_statement_details(raw, citation_token, citation_groups)
        citation_items = _merge_citation_items([], citation_groups, raw, citation_token)
        if (
            "citation_statement_type" not in details
            or "citation_statement_number" not in details
            or not citation_items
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


def _annotate_programmatic_reference_identity(ref_copy: dict[str, Any]) -> None:
    parsed_type = normalize_type(ref_copy.get("_parsed_type"))
    parsed_number = normalize_reference_label(ref_copy.get("_parsed_label"))
    if not parsed_type or not parsed_number:
        parsed_type, parsed_number = parse_absolute_reference(
            ref_copy.get("raw"),
            normalize_type_fn=normalize_type,
            normalize_reference_label_fn=normalize_reference_label,
        )

    if parsed_type and parsed_number:
        ref_copy["parsed_statement_type"] = parsed_type
        ref_copy["parsed_statement_number"] = parsed_number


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


def _ref_programmatic_identities(ref: dict[str, Any]) -> list[dict[str, Any]]:
    citation_items = ref.get("citation_items")
    normalized_citation_items: list[str] = []
    if isinstance(citation_items, list):
        normalized_citation_items = sorted({str(item).strip() for item in citation_items if str(item).strip()})

    citation_type = normalize_type(ref.get("citation_statement_type"))
    citation_locator = normalize_reference_label(ref.get("citation_statement_number") or ref.get("citation_locator"))
    if citation_type and citation_locator and normalized_citation_items:
        citation_joined = ",".join(normalized_citation_items)
        return [
            {
                "category": "semantic_locator",
                "signature": f"semantic_locator:{citation_type}|{citation_locator}|{citation_joined}",
                "statement_type": citation_type,
                "locator": citation_locator,
                "citation_items": normalized_citation_items,
            }
        ]

    equation_labels = ref.get("equation_labels")
    identities: list[dict[str, Any]] = []
    if isinstance(equation_labels, list):
        for label in equation_labels:
            normalized = normalize_reference_label(label)
            if normalized:
                identities.append(
                    {
                        "category": "equation",
                        "signature": f"equation:{normalized}",
                        "locator": normalized,
                    }
                )
    if identities:
        return identities

    statement_type = normalize_type(
        ref.get("parsed_statement_type")
        or ref.get("_parsed_type")
        or ref.get("citation_statement_type")
    )
    locator_candidates: list[str] = []
    if statement_type == "assumption":
        locator_candidates.extend(
            normalize_reference_label(item)
            for item in parse_assumption_labels(ref.get("raw"))
        )
    target_locator = normalize_reference_label(
        ref.get("target")
        or ref.get("parsed_statement_number")
        or ref.get("_parsed_label")
    )
    if target_locator:
        locator_candidates.insert(0, target_locator)

    deduped_locators: list[str] = []
    seen_locators: set[str] = set()
    for locator in locator_candidates:
        if locator and locator not in seen_locators:
            seen_locators.add(locator)
            deduped_locators.append(locator)

    if not statement_type or not deduped_locators:
        return []

    return [
        {
            "category": "statement",
            "signature": f"statement:{statement_type}|{locator}",
            "statement_type": statement_type,
            "locator": locator,
        }
        for locator in deduped_locators
    ]


def _extract_programmatic_references(statement: dict[str, Any]) -> list[dict[str, Any]]:
    own_type, own_labels = _statement_self_identity(statement)
    own_equations = _statement_self_equations(statement)

    refs: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str | None, str]] = set()
    for source_field in ("statement", "proof"):
        text = statement.get(source_field)
        if not isinstance(text, str) or not text.strip():
            continue

        extracted_refs = extract_references_from_text(text, reference_policy=PROGRAMMATIC_REFERENCE_POLICY)
        extracted_refs.extend(_extract_semantic_locator_references_from_text(text))

        for raw_ref in extracted_refs:
            if not isinstance(raw_ref, dict):
                continue

            ref_copy = dict(raw_ref)
            ref_copy["source_field"] = source_field
            enrich_reference_classification(ref_copy)
            _annotate_programmatic_reference_identity(ref_copy)
            identities = _ref_programmatic_identities(ref_copy)

            filtered_identities: list[dict[str, Any]] = []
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

            dedupe_key = (
                str(ref_copy.get("kind") or ""),
                str(ref_copy.get("raw") or ""),
                ref_copy.get("citation") if isinstance(ref_copy.get("citation"), str) else None,
                source_field,
            )
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            refs.append(ref_copy)

    return refs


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


def _expand_comparable_entries(refs: list[dict[str, Any]], *, origin: str) -> list[dict[str, Any]]:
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
            if not isinstance(identity, dict) or "signature" not in identity or "category" not in identity:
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
        "structured_raw": structured_entry.get("raw") if structured_entry is not None else None,
        "programmatic_raw": programmatic_entry.get("raw") if programmatic_entry is not None else None,
        "structured_identity": structured_entry.get("signature") if structured_entry is not None else None,
        "programmatic_identity": programmatic_entry.get("signature") if programmatic_entry is not None else None,
    }
    if match_confidence is not None:
        record["match_confidence"] = match_confidence
    if match_score is not None:
        record["match_score"] = match_score
    if structured_best_alternative_margin is not None:
        record["structured_best_alternative_margin"] = round(structured_best_alternative_margin, 4)
    if programmatic_best_alternative_margin is not None:
        record["programmatic_best_alternative_margin"] = round(programmatic_best_alternative_margin, 4)
    return record


def _locator_segments(locator: str | None) -> list[str]:
    if not isinstance(locator, str) or not locator:
        return []
    return [segment for segment in locator.split(".") if segment]


def _trailing_numeric_delta(left: str | None, right: str | None) -> int | None:
    left_segments = _locator_segments(left)
    right_segments = _locator_segments(right)
    if not left_segments or not right_segments:
        return None
    left_tail = left_segments[-1]
    right_tail = right_segments[-1]
    if left_tail.isdigit() and right_tail.isdigit():
        return abs(int(left_tail) - int(right_tail))
    return None


def _single_segment_numeric_typo(left_segments: list[str], right_segments: list[str]) -> tuple[bool, int | None, int | None]:
    if len(left_segments) != len(right_segments) or not left_segments:
        return False, None, None
    differing_positions = [
        idx for idx, (left_segment, right_segment) in enumerate(zip(left_segments, right_segments)) if left_segment != right_segment
    ]
    if len(differing_positions) != 1:
        return False, None, None
    position = differing_positions[0]
    left_segment = left_segments[position]
    right_segment = right_segments[position]
    if not (left_segment.isdigit() and right_segment.isdigit()):
        return False, position, None
    return abs(int(left_segment) - int(right_segment)) == 1, position, abs(int(left_segment) - int(right_segment))


def _locator_similarity(left: str | None, right: str | None) -> dict[str, Any]:
    left_text = str(left or "")
    right_text = str(right or "")
    edit_ratio = float(fuzz.ratio(left_text, right_text))
    partial_ratio = float(fuzz.partial_ratio(left_text, right_text))
    left_segments = _locator_segments(left_text)
    right_segments = _locator_segments(right_text)
    common_prefix = 0
    for left_segment, right_segment in zip(left_segments, right_segments):
        if left_segment != right_segment:
            break
        common_prefix += 1
    max_segment_count = max(len(left_segments), len(right_segments), 1)
    prefix_segment_ratio = (common_prefix / max_segment_count) * 100.0
    segment_count_match = len(left_segments) == len(right_segments)
    tail_numeric_delta = _trailing_numeric_delta(left_text, right_text)
    single_segment_numeric_typo, differing_segment_position, differing_segment_delta = _single_segment_numeric_typo(
        left_segments,
        right_segments,
    )

    composite = 0.45 * edit_ratio + 0.20 * partial_ratio + 0.35 * prefix_segment_ratio
    if not segment_count_match:
        composite -= 8.0
    if tail_numeric_delta is not None:
        composite -= min(tail_numeric_delta, 5) * 3.0
    if single_segment_numeric_typo:
        composite += 30.0
    effective_edit_ratio = max(edit_ratio, partial_ratio)

    return {
        "edit_ratio": round(edit_ratio, 4),
        "partial_ratio": round(partial_ratio, 4),
        "effective_edit_ratio": round(effective_edit_ratio, 4),
        "prefix_segment_ratio": round(prefix_segment_ratio, 4),
        "common_prefix_segments": common_prefix,
        "segment_count_match": segment_count_match,
        "tail_numeric_delta": tail_numeric_delta,
        "differing_segment_position": differing_segment_position,
        "differing_segment_delta": differing_segment_delta,
        "single_segment_numeric_typo": single_segment_numeric_typo,
        "composite": round(composite, 4),
    }


def _compatible_partition_key(entry: dict[str, Any]) -> tuple[Any, ...] | None:
    category = entry.get("category")
    if category == "statement":
        return ("statement", entry.get("statement_type"))
    if category == "semantic_locator":
        return (
            "semantic_locator",
            entry.get("statement_type"),
            tuple(entry.get("citation_items") or []),
        )
    if category == "equation":
        return ("equation",)
    return None


def _is_wrong_type_candidate(structured_entry: dict[str, Any], programmatic_entry: dict[str, Any]) -> bool:
    return (
        structured_entry.get("category") == "statement"
        and programmatic_entry.get("category") == "statement"
        and structured_entry.get("locator") == programmatic_entry.get("locator")
        and structured_entry.get("statement_type") != programmatic_entry.get("statement_type")
    )


def _pair_same_locator_wrong_type(
    structured_entries: list[dict[str, Any]],
    programmatic_entries: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    remaining_programmatic = list(programmatic_entries)
    remaining_structured: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []

    for structured_entry in structured_entries:
        match_index = next(
            (
                idx
                for idx, programmatic_entry in enumerate(remaining_programmatic)
                if _is_wrong_type_candidate(structured_entry, programmatic_entry)
            ),
            None,
        )
        if match_index is None:
            remaining_structured.append(structured_entry)
            continue

        programmatic_entry = remaining_programmatic.pop(match_index)
        mismatches.append(
            _mismatch_record(
                issue_type="same_locator_wrong_type",
                structured_entry=structured_entry,
                programmatic_entry=programmatic_entry,
            )
        )

    return remaining_structured, remaining_programmatic, mismatches


def _build_locator_edge(
    structured_index: int,
    programmatic_index: int,
    structured_entry: dict[str, Any],
    programmatic_entry: dict[str, Any],
) -> dict[str, Any] | None:
    if _compatible_partition_key(structured_entry) != _compatible_partition_key(programmatic_entry):
        return None
    if structured_entry.get("signature") == programmatic_entry.get("signature"):
        return None

    score = _locator_similarity(
        structured_entry.get("locator"),
        programmatic_entry.get("locator"),
    )
    if (
        score["composite"] < REF_MATCH_AMBIG_MIN_COMPOSITE
        or score["effective_edit_ratio"] < REF_MATCH_AMBIG_MIN_EDIT
    ):
        return None

    return {
        "structured_index": structured_index,
        "programmatic_index": programmatic_index,
        "structured_entry": structured_entry,
        "programmatic_entry": programmatic_entry,
        "score": score,
        "eligible": True,
        "high_confidence": False,
        "structured_best_alternative_margin": None,
        "programmatic_best_alternative_margin": None,
    }


def _annotate_edge_confidence(edges: list[dict[str, Any]]) -> None:
    by_structured: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_programmatic: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for edge in edges:
        by_structured[edge["structured_index"]].append(edge)
        by_programmatic[edge["programmatic_index"]].append(edge)

    for bucket in list(by_structured.values()) + list(by_programmatic.values()):
        bucket.sort(key=lambda edge: edge["score"]["composite"], reverse=True)

    for edge in edges:
        structured_bucket = by_structured[edge["structured_index"]]
        programmatic_bucket = by_programmatic[edge["programmatic_index"]]
        structured_runner_up = (
            structured_bucket[1]["score"]["composite"] if len(structured_bucket) > 1 else None
        )
        programmatic_runner_up = (
            programmatic_bucket[1]["score"]["composite"] if len(programmatic_bucket) > 1 else None
        )
        structured_margin = (
            edge["score"]["composite"] - structured_runner_up
            if structured_runner_up is not None
            else edge["score"]["composite"]
        )
        programmatic_margin = (
            edge["score"]["composite"] - programmatic_runner_up
            if programmatic_runner_up is not None
            else edge["score"]["composite"]
        )
        edge["structured_best_alternative_margin"] = structured_margin
        edge["programmatic_best_alternative_margin"] = programmatic_margin
        max_segment_count = max(
            len(_locator_segments(edge["structured_entry"].get("locator"))),
            len(_locator_segments(edge["programmatic_entry"].get("locator"))),
            1,
        )
        same_parent_context = edge["score"]["common_prefix_segments"] >= max_segment_count - 1
        edge["high_confidence"] = (
            edge["score"]["composite"] >= REF_MATCH_HIGH_MIN_COMPOSITE
            and edge["score"]["effective_edit_ratio"] >= REF_MATCH_HIGH_MIN_EDIT
            and structured_margin >= REF_MATCH_MARGIN_MIN
            and programmatic_margin >= REF_MATCH_MARGIN_MIN
            and same_parent_context
        )


def _run_ordered_match_dp(
    structured_entries: list[dict[str, Any]],
    programmatic_entries: list[dict[str, Any]],
    edge_lookup: dict[tuple[int, int], dict[str, Any]],
) -> set[tuple[int, int]]:
    rows = len(structured_entries)
    cols = len(programmatic_entries)
    dp = [[0.0] * (cols + 1) for _ in range(rows + 1)]
    choice: list[list[tuple[str, int, int] | None]] = [[None] * (cols + 1) for _ in range(rows + 1)]

    for i in range(rows - 1, -1, -1):
        for j in range(cols - 1, -1, -1):
            best_score = dp[i + 1][j]
            best_choice: tuple[str, int, int] | None = ("skip_structured", i + 1, j)

            if dp[i][j + 1] > best_score:
                best_score = dp[i][j + 1]
                best_choice = ("skip_programmatic", i, j + 1)

            edge = edge_lookup.get((i, j))
            if edge is not None:
                match_score = edge["score"]["composite"] + dp[i + 1][j + 1]
                if match_score > best_score:
                    best_score = match_score
                    best_choice = ("match", i + 1, j + 1)

            dp[i][j] = best_score
            choice[i][j] = best_choice

    matches: set[tuple[int, int]] = set()
    i = 0
    j = 0
    while i < rows and j < cols:
        next_choice = choice[i][j]
        if next_choice is None:
            break
        action, next_i, next_j = next_choice
        if action == "match":
            matches.add((i, j))
        i, j = next_i, next_j
    return matches


def _ambiguity_record(
    structured_entries: list[dict[str, Any]],
    programmatic_entries: list[dict[str, Any]],
    candidate_pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "issue_type": "ambiguous",
        "structured_identities": [entry["signature"] for entry in structured_entries],
        "programmatic_identities": [entry["signature"] for entry in programmatic_entries],
        "candidate_pairs": candidate_pairs,
    }


def _ordered_fuzzy_partition_match(
    structured_entries: list[dict[str, Any]],
    programmatic_entries: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    edges: list[dict[str, Any]] = []
    for structured_index, structured_entry in enumerate(structured_entries):
        for programmatic_index, programmatic_entry in enumerate(programmatic_entries):
            edge = _build_locator_edge(structured_index, programmatic_index, structured_entry, programmatic_entry)
            if edge is not None:
                edges.append(edge)

    if not edges:
        return structured_entries, programmatic_entries, [], []

    _annotate_edge_confidence(edges)
    high_confidence_lookup = {
        (edge["structured_index"], edge["programmatic_index"]): edge
        for edge in edges
        if edge["high_confidence"]
    }
    matched_pairs = _run_ordered_match_dp(structured_entries, programmatic_entries, high_confidence_lookup)

    used_structured = {left for left, _ in matched_pairs}
    used_programmatic = {right for _, right in matched_pairs}
    mismatches = [
        _mismatch_record(
            issue_type="same_type_wrong_locator",
            structured_entry=structured_entries[left],
            programmatic_entry=programmatic_entries[right],
            match_confidence="high",
            match_score=high_confidence_lookup[(left, right)]["score"],
            structured_best_alternative_margin=high_confidence_lookup[(left, right)]["structured_best_alternative_margin"],
            programmatic_best_alternative_margin=high_confidence_lookup[(left, right)]["programmatic_best_alternative_margin"],
        )
        for left, right in sorted(matched_pairs)
    ]

    leftover_structured = [entry for idx, entry in enumerate(structured_entries) if idx not in used_structured]
    leftover_programmatic = [entry for idx, entry in enumerate(programmatic_entries) if idx not in used_programmatic]

    leftover_structured_map = {
        idx: position for position, (idx, _) in enumerate(
            (item for item in enumerate(structured_entries) if item[0] not in used_structured)
        )
    }
    leftover_programmatic_map = {
        idx: position for position, (idx, _) in enumerate(
            (item for item in enumerate(programmatic_entries) if item[0] not in used_programmatic)
        )
    }

    eligible_edges = [
        edge
        for edge in edges
        if edge["structured_index"] not in used_structured and edge["programmatic_index"] not in used_programmatic
    ]

    if not eligible_edges:
        return leftover_structured, leftover_programmatic, mismatches, []

    graph: dict[tuple[str, int], set[tuple[str, int]]] = defaultdict(set)
    edge_by_nodes: dict[tuple[tuple[str, int], tuple[str, int]], dict[str, Any]] = {}
    for edge in eligible_edges:
        left_node = ("s", edge["structured_index"])
        right_node = ("p", edge["programmatic_index"])
        graph[left_node].add(right_node)
        graph[right_node].add(left_node)
        edge_by_nodes[(left_node, right_node)] = edge
        edge_by_nodes[(right_node, left_node)] = edge

    visited: set[tuple[str, int]] = set()
    ambiguity_records: list[dict[str, Any]] = []
    ambiguous_structured_indices: set[int] = set()
    ambiguous_programmatic_indices: set[int] = set()
    for node in list(graph):
        if node in visited:
            continue
        stack = [node]
        component_nodes: set[tuple[str, int]] = set()
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            component_nodes.add(current)
            stack.extend(neighbor for neighbor in graph[current] if neighbor not in visited)

        structured_component_indices = sorted(idx for side, idx in component_nodes if side == "s")
        programmatic_component_indices = sorted(idx for side, idx in component_nodes if side == "p")
        if not structured_component_indices or not programmatic_component_indices:
            continue

        candidate_pairs: list[dict[str, Any]] = []
        for structured_index in structured_component_indices:
            for programmatic_index in programmatic_component_indices:
                edge = next(
                    (
                        eligible_edge
                        for eligible_edge in eligible_edges
                        if eligible_edge["structured_index"] == structured_index
                        and eligible_edge["programmatic_index"] == programmatic_index
                    ),
                    None,
                )
                if edge is None:
                    continue
                candidate_pairs.append(
                    {
                        "structured_identity": structured_entries[structured_index]["signature"],
                        "programmatic_identity": programmatic_entries[programmatic_index]["signature"],
                        "score": edge["score"],
                        "high_confidence": edge["high_confidence"],
                        "structured_best_alternative_margin": round(edge["structured_best_alternative_margin"], 4),
                        "programmatic_best_alternative_margin": round(edge["programmatic_best_alternative_margin"], 4),
                    }
                )

        ambiguity_records.append(
            _ambiguity_record(
                [structured_entries[idx] for idx in structured_component_indices],
                [programmatic_entries[idx] for idx in programmatic_component_indices],
                candidate_pairs,
            )
        )
        ambiguous_structured_indices.update(structured_component_indices)
        ambiguous_programmatic_indices.update(programmatic_component_indices)

    final_structured = [
        entry
        for idx, entry in enumerate(leftover_structured)
        if idx not in {leftover_structured_map[src_idx] for src_idx in ambiguous_structured_indices if src_idx in leftover_structured_map}
    ]
    final_programmatic = [
        entry
        for idx, entry in enumerate(leftover_programmatic)
        if idx not in {leftover_programmatic_map[src_idx] for src_idx in ambiguous_programmatic_indices if src_idx in leftover_programmatic_map}
    ]

    return final_structured, final_programmatic, mismatches, ambiguity_records


def _ordered_fuzzy_match(
    structured_entries: list[dict[str, Any]],
    programmatic_entries: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    partitioned_structured: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    partitioned_programmatic: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    remaining_structured: list[dict[str, Any]] = []
    remaining_programmatic: list[dict[str, Any]] = []

    for entry in structured_entries:
        partition_key = _compatible_partition_key(entry)
        if partition_key is None:
            remaining_structured.append(entry)
            continue
        partitioned_structured[partition_key].append(entry)

    for entry in programmatic_entries:
        partition_key = _compatible_partition_key(entry)
        if partition_key is None:
            remaining_programmatic.append(entry)
            continue
        partitioned_programmatic[partition_key].append(entry)

    mismatches: list[dict[str, Any]] = []
    ambiguity_records: list[dict[str, Any]] = []
    all_partition_keys = sorted(set(partitioned_structured) | set(partitioned_programmatic))
    for partition_key in all_partition_keys:
        partition_structured = partitioned_structured.get(partition_key, [])
        partition_programmatic = partitioned_programmatic.get(partition_key, [])
        if not partition_structured:
            remaining_programmatic.extend(partition_programmatic)
            continue
        if not partition_programmatic:
            remaining_structured.extend(partition_structured)
            continue

        leftover_structured, leftover_programmatic, partition_mismatches, partition_ambiguities = (
            _ordered_fuzzy_partition_match(partition_structured, partition_programmatic)
        )
        remaining_structured.extend(leftover_structured)
        remaining_programmatic.extend(leftover_programmatic)
        mismatches.extend(partition_mismatches)
        ambiguity_records.extend(partition_ambiguities)

    return remaining_structured, remaining_programmatic, mismatches, ambiguity_records


def _consume_exact_matches(
    structured_entries: list[dict[str, Any]],
    programmatic_entries: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    remaining_programmatic = list(programmatic_entries)
    exact_matches = 0
    remaining_structured: list[dict[str, Any]] = []
    for structured_entry in structured_entries:
        match_index = next(
            (
                idx
                for idx, programmatic_entry in enumerate(remaining_programmatic)
                if programmatic_entry["signature"] == structured_entry["signature"]
            ),
            None,
        )
        if match_index is None:
            remaining_structured.append(structured_entry)
            continue
        exact_matches += 1
        remaining_programmatic.pop(match_index)
    return remaining_structured, remaining_programmatic, exact_matches


def _pair_statement_mismatches(
    structured_entries: list[dict[str, Any]],
    programmatic_entries: list[dict[str, Any]],
    *,
    issue_type: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    remaining_programmatic = list(programmatic_entries)
    remaining_structured: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []

    for structured_entry in structured_entries:
        if structured_entry.get("category") != "statement":
            remaining_structured.append(structured_entry)
            continue

        match_index = None
        for idx, programmatic_entry in enumerate(remaining_programmatic):
            if programmatic_entry.get("category") != "statement":
                continue
            if issue_type == "same_type_wrong_locator":
                if (
                    programmatic_entry.get("statement_type") == structured_entry.get("statement_type")
                    and programmatic_entry.get("locator") != structured_entry.get("locator")
                ):
                    match_index = idx
                    break
            elif issue_type == "same_locator_wrong_type":
                if (
                    programmatic_entry.get("locator") == structured_entry.get("locator")
                    and programmatic_entry.get("statement_type") != structured_entry.get("statement_type")
                ):
                    match_index = idx
                    break

        if match_index is None:
            remaining_structured.append(structured_entry)
            continue

        programmatic_entry = remaining_programmatic.pop(match_index)
        mismatches.append(
            _mismatch_record(
                issue_type=issue_type,
                structured_entry=structured_entry,
                programmatic_entry=programmatic_entry,
            )
        )

    return remaining_structured, remaining_programmatic, mismatches


def audit_references_for_statement(
    statement: dict[str, Any],
    structured_refs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    programmatic_refs = _extract_programmatic_references(statement)
    structured_entries = _expand_comparable_entries(structured_refs, origin="structured")
    programmatic_entries = _expand_comparable_entries(programmatic_refs, origin="programmatic")

    remaining_structured, remaining_programmatic, exact_matches = _consume_exact_matches(
        structured_entries,
        programmatic_entries,
    )
    remaining_structured, remaining_programmatic, wrong_type = _pair_same_locator_wrong_type(
        remaining_structured,
        remaining_programmatic,
    )
    remaining_structured, remaining_programmatic, wrong_locator, ambiguities = _ordered_fuzzy_match(
        remaining_structured,
        remaining_programmatic,
    )

    mismatches = wrong_type + wrong_locator + ambiguities
    mismatches.extend(
        _mismatch_record(
            issue_type="structured_only",
            structured_entry=entry,
            programmatic_entry=None,
        )
        for entry in remaining_structured
    )
    mismatches.extend(
        _mismatch_record(
            issue_type="programmatic_only",
            structured_entry=None,
            programmatic_entry=entry,
        )
        for entry in remaining_programmatic
    )

    audit = {
        "structured_comparable_reference_total": len(structured_entries),
        "programmatic_reference_total": len(programmatic_entries),
        "exact_match_total": exact_matches,
        "same_type_wrong_locator_total": len(wrong_locator),
        "same_locator_wrong_type_total": len(wrong_type),
        "ambiguous_total": len(ambiguities),
        "structured_only_total": len(remaining_structured),
        "programmatic_only_total": len(remaining_programmatic),
        "mismatches": mismatches,
    }
    return programmatic_refs, audit


def discover_part_files(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.glob(PART_PATTERN) if path.is_file())


def load_flattened_statements(
    part_files: list[Path],
) -> tuple[list[dict[str, Any]], int, int, list[str]]:
    statements: list[dict[str, Any]] = []
    processed = 0
    skipped = 0
    source_files: list[str] = []

    for part_file in part_files:
        try:
            payload = json.loads(part_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable JSON file %s: %s", part_file, exc)
            skipped += 1
            continue

        response = payload.get("response")
        if not isinstance(response, list):
            logger.warning("Skipping %s: missing or non-list 'response'", part_file)
            skipped += 1
            continue

        source_file = payload.get("source_file")
        if isinstance(source_file, str) and source_file:
            source_files.append(source_file)

        processed += 1
        for local_idx, item in enumerate(response):
            if not isinstance(item, dict):
                logger.warning(
                    "Skipping non-object statement in %s at response[%d]",
                    part_file.name,
                    local_idx,
                )
                continue

            entry = dict(item)
            entry["index"] = len(statements)
            entry["part_file"] = part_file.name
            entry["part_statement_index"] = local_idx
            statements.append(entry)

    return statements, processed, skipped, source_files


def build_statement_registry(statements: list[dict[str, Any]]) -> dict[tuple[str, str], list[int]]:
    registry: dict[tuple[str, str], list[int]] = defaultdict(list)

    for statement in statements:
        statement_type = normalize_type(statement.get("type"))
        if statement_type not in RESOLVABLE_TYPE_CANONICAL:
            continue

        label_candidates = {
            normalize_label(statement.get("author_label")),
            normalize_label(statement.get("system_number")),
        }
        for label in label_candidates:
            if label:
                registry[(statement_type, label)].append(statement["index"])

    return registry


def build_equation_statement_registry(statements: list[dict[str, Any]]) -> dict[str, list[int]]:
    eq_registry: dict[str, list[int]] = defaultdict(list)
    for statement in statements:
        statement_index = statement["index"]
        equations = statement.get("equations")
        if not isinstance(equations, list):
            continue
        for raw_eq in equations:
            normalized = normalize_label(raw_eq)
            if normalized:
                eq_registry[normalized].append(statement_index)
    return eq_registry


def choose_nearest_candidate(source_index: int, candidates: list[int]) -> int | None:
    if not candidates:
        return None
    return min(candidates, key=lambda candidate: (abs(candidate - source_index), candidate))


def _statement_label_keys(statement: dict[str, Any]) -> set[str]:
    keys: set[str] = set()
    for field in ("author_label", "system_number"):
        normalized = normalize_label(statement.get(field))
        if normalized:
            keys.add(normalized)
    return keys


def _typed_label_suffix_match(statement: dict[str, Any], parsed_type: str | None, parsed_label: str | None) -> bool:
    if not parsed_type or not parsed_label:
        return False

    for raw_label in _statement_label_keys(statement):
        match = re.match(r"^(?P<prefix>[A-Za-z]+)[:._-]+(?P<suffix>.+)$", raw_label)
        if not match:
            continue
        prefix = normalize_type(match.group("prefix"))
        suffix = normalize_reference_label(match.group("suffix"))
        if prefix == parsed_type and suffix == parsed_label:
            return True
    return False


def _candidate_resolution_score(
    *,
    source_statement: dict[str, Any],
    candidate_statement: dict[str, Any],
    requested_label: str | None,
    parsed_label: str | None,
    parsed_type: str | None,
) -> dict[str, Any]:
    candidate_labels = _statement_label_keys(candidate_statement)
    same_part = source_statement.get("part_file") == candidate_statement.get("part_file")
    distance = abs(candidate_statement["index"] - source_statement["index"])
    self_link = candidate_statement["index"] == source_statement["index"]
    label_match_target = bool(requested_label and requested_label in candidate_labels)
    label_match_raw = bool(parsed_label and parsed_label in candidate_labels)
    typed_suffix_match = _typed_label_suffix_match(candidate_statement, parsed_type, requested_label or parsed_label)

    score = 0.0
    if label_match_target:
        score += 120.0
    if label_match_raw:
        score += 95.0 if parsed_label != requested_label else 20.0
    if typed_suffix_match:
        score += 30.0
    if same_part:
        score += 16.0
    score -= min(distance, 80) * 8.0
    if self_link:
        score -= 160.0

    return {
        "index": candidate_statement["index"],
        "type": candidate_statement.get("type"),
        "part_file": candidate_statement.get("part_file"),
        "labels": sorted(candidate_labels),
        "distance": distance,
        "same_part": same_part,
        "self_link": self_link,
        "label_match_target": label_match_target,
        "label_match_raw": label_match_raw,
        "typed_suffix_match": typed_suffix_match,
        "score": round(score, 3),
    }


def _resolve_candidate_choice(
    *,
    source_statement: dict[str, Any],
    statements: list[dict[str, Any]],
    candidate_indices: list[int],
    requested_label: str | None,
    parsed_label: str | None,
    parsed_type: str | None,
) -> CandidateResolutionDecision:
    if not candidate_indices:
        return CandidateResolutionDecision(
            chosen_index=None,
            reason="not_found",
            confidence="low",
            candidate_resolutions=[],
        )

    ranked = sorted(
        (
            _candidate_resolution_score(
                source_statement=source_statement,
                candidate_statement=statements[idx],
                requested_label=requested_label,
                parsed_label=parsed_label,
                parsed_type=parsed_type,
            )
            for idx in candidate_indices
        ),
        key=lambda item: (-item["score"], item["distance"], item["index"]),
    )

    top = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None
    margin = top["score"] - runner_up["score"] if runner_up is not None else None

    if top["self_link"]:
        if runner_up is None or top["score"] >= runner_up["score"] + RESOLUTION_MARGIN_MIN:
            return CandidateResolutionDecision(
                chosen_index=None,
                reason="self_link_conflict",
                confidence="low",
                candidate_resolutions=ranked[:3],
            )
        return CandidateResolutionDecision(
            chosen_index=None,
            reason="self_link_conflict",
            confidence="low",
            candidate_resolutions=ranked[:3],
        )

    if runner_up is not None and margin is not None and margin < RESOLUTION_MARGIN_MIN:
        return CandidateResolutionDecision(
            chosen_index=None,
            reason="ambiguous_candidates",
            confidence="low",
            candidate_resolutions=ranked[:3],
        )

    confidence = "medium"
    if top["score"] >= RESOLUTION_HIGH_CONFIDENCE_SCORE and (
        runner_up is None or margin is None or margin >= RESOLUTION_HIGH_CONFIDENCE_MARGIN
    ):
        confidence = "high"

    return CandidateResolutionDecision(
        chosen_index=top["index"],
        reason="resolved",
        confidence=confidence,
        candidate_resolutions=ranked[:3],
    )


def _set_resolution_metadata(
    ref_copy: dict[str, Any],
    *,
    method: str,
    confidence: str,
    candidate_resolutions: list[dict[str, Any]] | None = None,
    sub_locator: str | None = None,
) -> None:
    ref_copy["resolution_method"] = method
    ref_copy["resolution_confidence"] = confidence
    if candidate_resolutions:
        ref_copy["candidate_resolutions"] = candidate_resolutions
    else:
        ref_copy.pop("candidate_resolutions", None)
    if sub_locator:
        ref_copy["sub_locator"] = sub_locator
    else:
        ref_copy.pop("sub_locator", None)


def _resolve_source_path(raw: str) -> Path | None:
    candidate = Path(raw)
    if candidate.exists():
        return candidate
    relative = Path.cwd() / raw
    if relative.exists():
        return relative
    return None


def derive_bbox_file(source_files: list[str]) -> tuple[str | None, Path | None]:
    for raw_source in source_files:
        source_path = _resolve_source_path(raw_source)
        if source_path is None:
            continue
        if source_path.parent.name != "split":
            continue
        paper_dir = source_path.parent.parent
        paper_id = paper_dir.name
        bbox_file = paper_dir / f"{paper_id}.json"
        if bbox_file.exists():
            return paper_id, bbox_file
    return None, None


def _is_equation_like_bbox_block(raw_block: dict[str, Any], content: str) -> bool:
    label = str(raw_block.get("label") or "").lower()
    native_label = str(raw_block.get("native_label") or "").lower()
    if any(token in label for token in ("formula", "equation", "math")):
        return True
    if any(token in native_label for token in ("formula", "equation", "math")):
        return True
    return bool(MATHY_CONTENT_RE.search(content))


def load_bbox_index(source_files: list[str]) -> dict[str, Any] | None:
    paper_id, bbox_file = derive_bbox_file(source_files)
    if not paper_id or not bbox_file:
        return None

    try:
        payload = json.loads(bbox_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("Could not parse bbox file: %s", bbox_file)
        return None

    if not isinstance(payload, list):
        logger.warning("Unexpected bbox schema in %s", bbox_file)
        return None

    blocks: list[dict[str, Any]] = []
    tag_to_blocks: dict[str, list[int]] = defaultdict(list)
    paren_eq_to_blocks: dict[str, list[int]] = defaultdict(list)
    page_to_blocks: dict[int, list[int]] = defaultdict(list)
    block_position_in_page: dict[int, int] = {}

    for page_index, page in enumerate(payload):
        if not isinstance(page, list):
            continue
        for page_seq, raw_block in enumerate(page):
            if not isinstance(raw_block, dict):
                continue
            content = raw_block.get("content")
            if not isinstance(content, str) or not content.strip():
                continue

            global_block_index = len(blocks)
            block = {
                "paper_id": paper_id,
                "page_index": page_index,
                "page_block_seq": page_seq,
                "block_index": raw_block.get("index", page_seq),
                "global_block_index": global_block_index,
                "label": raw_block.get("label"),
                "native_label": raw_block.get("native_label"),
                "bbox_2d": raw_block.get("bbox_2d"),
                "polygon": raw_block.get("polygon"),
                "content": content,
                "norm": normalize_statement_text(content),
            }
            blocks.append(block)
            page_to_blocks[page_index].append(global_block_index)
            block_position_in_page[global_block_index] = len(page_to_blocks[page_index]) - 1

            for match in TAG_RE.finditer(content):
                tag_label = normalize_label(match.group(1))
                if tag_label:
                    tag_to_blocks[tag_label].append(global_block_index)

            if _is_equation_like_bbox_block(raw_block, content):
                for match in PAREN_BBOX_EQ_RE.finditer(content):
                    paren_label = normalize_reference_label(match.group(1))
                    if paren_label:
                        paren_eq_to_blocks[paren_label].append(global_block_index)

    return {
        "paper_id": paper_id,
        "bbox_file": str(bbox_file),
        "blocks": blocks,
        "tag_to_blocks": tag_to_blocks,
        "paren_eq_to_blocks": paren_eq_to_blocks,
        "page_to_blocks": page_to_blocks,
        "block_position_in_page": block_position_in_page,
    }


def _bbox_snapshot(
    block: dict[str, Any],
    *,
    matched_equation_label: str,
    distance_to_anchor: int | None,
    match_score: dict[str, float] | None = None,
) -> dict[str, Any]:
    snapshot = {
        "paper_id": block["paper_id"],
        "page_index": block["page_index"],
        "block_index": block["block_index"],
        "global_block_index": block["global_block_index"],
        "label": block.get("label"),
        "native_label": block.get("native_label"),
        "bbox_2d": block.get("bbox_2d"),
        "polygon": block.get("polygon"),
        "text_excerpt": block.get("content", "")[:220],
        "matched_equation_label": matched_equation_label,
        "distance_to_anchor": distance_to_anchor,
        "match_score": match_score,
    }
    return snapshot


def _build_anchor_candidates(
    statement_text: str,
    bbox_index: dict[str, Any],
    topk: int,
) -> list[dict[str, Any]]:
    statement_norm = normalize_statement_text(statement_text)
    if not statement_norm:
        return []

    blocks: list[dict[str, Any]] = bbox_index["blocks"]
    page_to_blocks: dict[int, list[int]] = bbox_index["page_to_blocks"]

    accepted: list[dict[str, Any]] = []
    best_fallback: dict[str, Any] | None = None

    for page_index, page_block_indices in page_to_blocks.items():
        size = len(page_block_indices)
        for start in range(size):
            for length in (1, 2, 3):
                if start + length > size:
                    break
                span_indices = page_block_indices[start : start + length]
                span_blocks = [blocks[idx] for idx in span_indices]
                window_text = "\n".join(block["content"] for block in span_blocks)
                window_norm = normalize_statement_text(window_text)
                if not window_norm:
                    continue

                scores = score_statements(statement_norm, window_norm)
                score_dict = scores.as_dict(precision=4)
                candidate = {
                    "page_index": page_index,
                    "start_global_block_index": span_indices[0],
                    "end_global_block_index": span_indices[-1],
                    "anchor_global_block_index": span_indices[0],
                    "match_score": score_dict,
                    "bbox_refs": [
                        _bbox_snapshot(
                            block,
                            matched_equation_label="anchor",
                            distance_to_anchor=0,
                            match_score=score_dict,
                        )
                        for block in span_blocks
                    ],
                }

                passes = (
                    scores.token_set_ratio >= ANCHOR_TOKEN_SET_MIN
                    or scores.partial_ratio >= ANCHOR_PARTIAL_MIN
                )
                if passes:
                    accepted.append(candidate)

                if best_fallback is None:
                    best_fallback = candidate
                else:
                    current = best_fallback["match_score"]
                    if (
                        candidate["match_score"]["composite"] > current["composite"]
                        or (
                            candidate["match_score"]["composite"] == current["composite"]
                            and candidate["match_score"]["token_set_ratio"] > current["token_set_ratio"]
                        )
                    ):
                        best_fallback = candidate

    candidates = accepted
    if not candidates and best_fallback and best_fallback["match_score"]["composite"] >= ANCHOR_FALLBACK_COMPOSITE_MIN:
        candidates = [best_fallback]

    candidates.sort(
        key=lambda item: (
            -item["match_score"]["composite"],
            -item["match_score"]["token_set_ratio"],
            -item["match_score"]["partial_ratio"],
            item["start_global_block_index"],
        )
    )
    return candidates[: max(1, topk)]


def _match_equation_label_to_bboxes(
    label: str,
    bbox_index: dict[str, Any],
    anchor_global_index: int | None,
    near_window: int,
    global_fallback: bool,
    excluded_positions: set[int] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    blocks = bbox_index["blocks"]
    excluded = excluded_positions or set()

    def _select_positions(
        positions: list[int],
        *,
        near_source: str,
        global_source: str,
    ) -> tuple[str, list[int]]:
        usable_positions = [pos for pos in positions if pos not in excluded]
        if not usable_positions and positions:
            # No alternative candidates. Keep conservative behavior and avoid
            # self-reference by not forcing excluded matches.
            return "unmatched", []

        selected_positions: list[int] = []
        source = "unmatched"

        if anchor_global_index is not None:
            near_positions = [pos for pos in usable_positions if abs(pos - anchor_global_index) <= near_window]
            if near_positions:
                selected_positions = near_positions
                source = near_source

        if not selected_positions and global_fallback:
            selected_positions = usable_positions
            source = global_source

        return source, selected_positions

    tag_positions = list(bbox_index["tag_to_blocks"].get(label, []))
    source, selected_positions = _select_positions(
        tag_positions,
        near_source="near_bbox_tag",
        global_source="global_bbox_tag",
    )

    if not selected_positions:
        paren_positions = list(bbox_index.get("paren_eq_to_blocks", {}).get(label, []))
        source, selected_positions = _select_positions(
            paren_positions,
            near_source="near_bbox_paren",
            global_source="global_bbox_paren",
        )

    if not selected_positions:
        return "unmatched", []

    selected_positions.sort(
        key=lambda pos: (
            abs(pos - anchor_global_index) if anchor_global_index is not None else 10**9,
            blocks[pos]["page_index"],
            blocks[pos]["global_block_index"],
        )
    )

    snapshots: list[dict[str, Any]] = []
    for pos in selected_positions:
        block = blocks[pos]
        distance = abs(pos - anchor_global_index) if anchor_global_index is not None else None
        snapshots.append(
            _bbox_snapshot(
                block,
                matched_equation_label=label,
                distance_to_anchor=distance,
            )
        )

    return source, snapshots


def _associate_bbox_to_statement(
    bbox_ref: dict[str, Any],
    *,
    referring_statement_index: int,
    statements: list[dict[str, Any]],
    statement_norms: dict[int, str],
    bbox_index: dict[str, Any],
) -> tuple[int | None, dict[str, float] | None]:
    blocks = bbox_index["blocks"]
    page_to_blocks = bbox_index["page_to_blocks"]
    block_position_in_page = bbox_index["block_position_in_page"]

    global_idx = bbox_ref["global_block_index"]
    block = blocks[global_idx]
    page_index = block["page_index"]
    page_block_indices = page_to_blocks.get(page_index, [])
    if not page_block_indices:
        return None, None

    center_pos = block_position_in_page.get(global_idx)
    if center_pos is None:
        return None, None

    left = max(0, center_pos - 2)
    right = min(len(page_block_indices), center_pos + 3)
    context_indices = page_block_indices[left:right]
    context_text = "\n".join(blocks[idx]["content"] for idx in context_indices)
    context_norm = normalize_statement_text(context_text)
    if not context_norm:
        return None, None

    accepted: list[tuple[int, dict[str, float]]] = []
    for statement in statements:
        statement_index = statement["index"]
        target_norm = statement_norms.get(statement_index, "")
        if not target_norm:
            continue
        scores = score_statements(context_norm, target_norm)
        if (
            scores.token_set_ratio >= ASSOC_TOKEN_SET_MIN
            and scores.partial_ratio >= ASSOC_PARTIAL_MIN
            and scores.composite >= ASSOC_COMPOSITE_MIN
        ):
            accepted.append((statement_index, scores.as_dict(precision=4)))

    if not accepted:
        return None, None

    accepted.sort(
        key=lambda item: (
            -item[1]["composite"],
            abs(item[0] - referring_statement_index),
            item[0],
        )
    )
    return accepted[0][0], accepted[0][1]


def _dedupe_bbox_refs(refs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for ref in refs:
        key = (
            ref.get("paper_id"),
            ref.get("page_index"),
            ref.get("block_index"),
            ref.get("global_block_index"),
            ref.get("matched_equation_label"),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(ref)
    return deduped


def _link_equation_reference(
    ref_copy: dict[str, Any],
    *,
    statement: dict[str, Any],
    statements: list[dict[str, Any]],
    statement_norms: dict[int, str],
    equation_statement_registry: dict[str, list[int]],
    bbox_index: dict[str, Any] | None,
    anchor_cache: dict[int, list[dict[str, Any]]],
    bbox_near_window: int,
    bbox_global_fallback: bool,
    bbox_anchor_topk: int,
    allow_statement_links: bool,
    stats: dict[str, int],
) -> list[int]:
    stats["equation_references_total"] += 1

    raw_labels = ref_copy.get("equation_labels")
    normalized_labels: list[str] = []
    seen_labels: set[str] = set()
    if isinstance(raw_labels, list):
        for label in raw_labels:
            normalized = normalize_label(label)
            if normalized and normalized not in seen_labels:
                seen_labels.add(normalized)
                normalized_labels.append(normalized)

    search_mode = "near_then_global" if bbox_global_fallback else "near_only"
    equation_link = {
        "status": "unresolved",
        "equation_labels": normalized_labels,
        "search_mode": search_mode,
        "statement_anchor_bboxes": [],
        "equation_bbox_matches": [],
        "linked_statement_indices": [],
        "linked_bbox_refs": [],
    }

    if not normalized_labels:
        stats["equation_references_unresolved"] += 1
        ref_copy["equation_link"] = equation_link
        return []

    stats["equation_labels_total"] += len(normalized_labels)

    statement_index = statement["index"]
    anchors: list[dict[str, Any]] = []
    if bbox_index:
        if statement_index not in anchor_cache:
            anchor_cache[statement_index] = _build_anchor_candidates(
                statement.get("statement", ""),
                bbox_index,
                topk=bbox_anchor_topk,
            )
        anchors = anchor_cache.get(statement_index, [])
    equation_link["statement_anchor_bboxes"] = anchors

    primary_anchor_index = anchors[0]["anchor_global_block_index"] if anchors else None
    excluded_positions: set[int] = set()
    if bbox_index and anchors:
        max_index = len(bbox_index["blocks"]) - 1
        for anchor in anchors:
            start = int(anchor.get("start_global_block_index", anchor.get("anchor_global_block_index", -1)))
            end = int(anchor.get("end_global_block_index", start))
            if start < 0:
                continue
            for pos in range(max(0, start), min(max_index, end) + 1):
                block = bbox_index["blocks"][pos]
                if not _is_equation_like_bbox_block(block, block.get("content", "")):
                    excluded_positions.add(pos)
            if start - 1 >= 0:
                prev_block = bbox_index["blocks"][start - 1]
                if not _is_equation_like_bbox_block(prev_block, prev_block.get("content", "")):
                    excluded_positions.add(start - 1)
            if end + 1 <= max_index:
                next_block = bbox_index["blocks"][end + 1]
                if not _is_equation_like_bbox_block(next_block, next_block.get("content", "")):
                    excluded_positions.add(end + 1)

    linked_statement_indices: set[int] = set()
    linked_bbox_refs: list[dict[str, Any]] = []

    for label in normalized_labels:
        label_match = {
            "equation_label": label,
            "source": "unmatched",
            "bbox_refs": [],
            "statement_indices": [],
        }

        bbox_refs: list[dict[str, Any]] = []
        source = "unmatched"
        if bbox_index:
            source, bbox_refs = _match_equation_label_to_bboxes(
                label,
                bbox_index,
                anchor_global_index=primary_anchor_index,
                near_window=bbox_near_window,
                global_fallback=bbox_global_fallback,
                excluded_positions=excluded_positions,
            )

        label_statement_indices: set[int] = set()
        if bbox_refs:
            if source.startswith("near_bbox"):
                stats["equation_labels_matched_near_bbox"] += 1
            elif source.startswith("global_bbox"):
                stats["equation_labels_matched_global_bbox"] += 1

            if allow_statement_links:
                association_candidates: list[tuple[int, dict[str, float]]] = []
                for bbox_ref in bbox_refs:
                    match_idx, match_score = _associate_bbox_to_statement(
                        bbox_ref,
                        referring_statement_index=statement_index,
                        statements=statements,
                        statement_norms=statement_norms,
                        bbox_index=bbox_index,
                    )
                    if match_idx is not None and match_score is not None:
                        bbox_ref["match_score"] = match_score
                        association_candidates.append((match_idx, match_score))

                if association_candidates:
                    association_candidates.sort(
                        key=lambda item: (
                            -item[1]["composite"],
                            abs(item[0] - statement_index),
                            item[0],
                        )
                    )
                    label_statement_indices.add(association_candidates[0][0])

        else:
            fallback_indices = list(equation_statement_registry.get(label, []))
            if fallback_indices and allow_statement_links:
                source = "statement_equations_fallback"
                stats["equation_labels_matched_statement_fallback"] += 1
                label_statement_indices.update(fallback_indices)

        if source == "unmatched":
            stats["equation_labels_unmatched"] += 1

        label_match["source"] = source
        label_match["bbox_refs"] = bbox_refs
        label_match["statement_indices"] = sorted(label_statement_indices)
        equation_link["equation_bbox_matches"].append(label_match)

        linked_statement_indices.update(label_statement_indices)
        linked_bbox_refs.extend(bbox_refs)

    sorted_statement_indices = sorted(linked_statement_indices)
    if sorted_statement_indices:
        equation_link["status"] = "linked_statement"
        equation_link["linked_statement_indices"] = sorted_statement_indices
        stats["equation_references_linked_statement"] += 1
    elif linked_bbox_refs:
        equation_link["status"] = "linked_bbox_only"
        equation_link["linked_bbox_refs"] = _dedupe_bbox_refs(linked_bbox_refs)
        stats["equation_references_linked_bbox_only"] += 1
    else:
        equation_link["status"] = "unresolved"
        stats["equation_references_unresolved"] += 1

    ref_copy["equation_link"] = equation_link
    return sorted_statement_indices


def _normalize_resolved_indices(ref_copy: dict[str, Any]) -> list[int]:
    indices: list[int] = []
    if isinstance(ref_copy.get("resolved_indices"), list):
        for item in ref_copy["resolved_indices"]:
            if isinstance(item, int):
                indices.append(item)
    resolved_index = ref_copy.get("resolved_index")
    if isinstance(resolved_index, int):
        indices.append(resolved_index)

    deduped = sorted(set(indices))
    return deduped


def _set_resolved_from_indices(
    ref_copy: dict[str, Any],
    indices: list[int],
    *,
    statement_index: int,
    statements: list[dict[str, Any]],
    preferred_primary: int | None = None,
) -> None:
    if not indices:
        ref_copy["resolved_index"] = None
        ref_copy["resolved_type"] = None
        ref_copy.pop("resolved_indices", None)
        return

    if preferred_primary is not None and preferred_primary in indices:
        primary = preferred_primary
    else:
        primary = choose_nearest_candidate(statement_index, indices)
    if primary is None:
        ref_copy["resolved_index"] = None
        ref_copy["resolved_type"] = None
        ref_copy.pop("resolved_indices", None)
        return

    ref_copy["resolved_index"] = primary
    primary_type = statements[primary].get("type")
    ref_copy["resolved_type"] = primary_type if isinstance(primary_type, str) else None

    if len(indices) > 1:
        ref_copy["resolved_indices"] = sorted(set(indices))
    else:
        ref_copy.pop("resolved_indices", None)


def _resolve_primary_absolute_reference(
    ref_copy: dict[str, Any],
    *,
    statement: dict[str, Any],
    statements: list[dict[str, Any]],
    registry: dict[tuple[str, str], list[int]],
) -> None:
    parsed_type, parsed_label_from_raw = parse_absolute_reference(
        ref_copy.get("raw"),
        normalize_type_fn=normalize_type,
        normalize_reference_label_fn=normalize_reference_label,
    )
    target_label = normalize_reference_label(ref_copy.get("target"))
    sub_locator = parse_sub_locator(ref_copy.get("raw"))

    selected_labels: list[str] = []
    method = "absolute_parse_failure"
    if target_label:
        selected_labels = [target_label]
        method = "absolute_target_registry"
    elif parsed_type == "assumption":
        assumption_labels = [normalize_label(lbl) for lbl in parse_assumption_labels(ref_copy.get("raw"))]
        selected_labels = [lbl for lbl in assumption_labels if lbl]
        method = "absolute_assumption_registry"
    elif parsed_label_from_raw:
        selected_labels = [parsed_label_from_raw]
        method = "absolute_raw_registry"

    resolved_indices: list[int] = []
    seen_indices: set[int] = set()
    candidate_resolutions: list[dict[str, Any]] = []
    failure_reason = "not_found"
    confidence = "low"
    if parsed_type and selected_labels:
        for label in selected_labels:
            key = (parsed_type, label)
            candidates = registry.get(key, [])
            decision = _resolve_candidate_choice(
                source_statement=statement,
                statements=statements,
                candidate_indices=candidates,
                requested_label=label,
                parsed_label=parsed_label_from_raw,
                parsed_type=parsed_type,
            )
            if decision.chosen_index is not None and decision.chosen_index not in seen_indices:
                seen_indices.add(decision.chosen_index)
                resolved_indices.append(decision.chosen_index)
                confidence = "high" if decision.confidence == "high" and confidence != "medium" else "medium"
                continue

            failure_reason = decision.reason
            for candidate in decision.candidate_resolutions:
                enriched = dict(candidate)
                enriched["requested_label"] = label
                candidate_resolutions.append(enriched)

    preferred_primary: int | None = None
    if parsed_type == "assumption" and len(selected_labels) > 1 and resolved_indices:
        # For explicit ranges like "Assumptions 1-3", keep the first resolved
        # label as primary for deterministic ordering semantics.
        preferred_primary = resolved_indices[0]

    _set_resolved_from_indices(
        ref_copy,
        resolved_indices,
        statement_index=statement["index"],
        statements=statements,
        preferred_primary=preferred_primary,
    )

    if resolved_indices:
        final_confidence = "high" if confidence == "high" and len(resolved_indices) == len(selected_labels) else "medium"
        _set_resolution_metadata(
            ref_copy,
            method=method,
            confidence=final_confidence,
            sub_locator=sub_locator,
        )
        return

    unresolved_method = method
    if method == "absolute_parse_failure":
        unresolved_method = "absolute_parse_failure"
    elif failure_reason == "ambiguous_candidates":
        unresolved_method = "absolute_ambiguous_candidates"
    elif failure_reason == "self_link_conflict":
        unresolved_method = "absolute_self_link_conflict"
    else:
        unresolved_method = "absolute_not_found"

    _set_resolution_metadata(
        ref_copy,
        method=unresolved_method,
        confidence="low",
        candidate_resolutions=candidate_resolutions,
        sub_locator=sub_locator,
    )


def _resolve_semantic_reference(
    ref_copy: dict[str, Any],
    *,
    statement: dict[str, Any],
    statements: list[dict[str, Any]],
    registry: dict[tuple[str, str], list[int]],
) -> None:
    _ = (statement, statements, registry)
    parsed_type = normalize_type(ref_copy.get("citation_statement_type"))
    parsed_label = normalize_reference_label(
        ref_copy.get("citation_statement_number") or ref_copy.get("citation_locator")
    )
    sub_locator = parse_sub_locator(ref_copy.get("raw"))

    if not parsed_type or not parsed_label:
        _set_resolution_metadata(
            ref_copy,
            method="semantic_locator_unavailable",
            confidence="low",
            sub_locator=sub_locator,
        )
        return

    _set_resolution_metadata(
        ref_copy,
        method="semantic_locator_deferred",
        confidence="high" if ref_copy.get("citation_items") else "medium",
        sub_locator=sub_locator,
    )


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


def _expand_reference_variants(ref: dict[str, Any]) -> list[dict[str, Any]]:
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


def _assign_analysis_status(ref_copy: dict[str, Any]) -> str:
    if _is_success_reference(ref_copy):
        status = "success"
    elif _is_citation_reference(ref_copy):
        status = "citation"
    else:
        status = "failure"
    ref_copy["analysis_status"] = status
    return status


def resolve_references(
    statements: list[dict[str, Any]],
    registry: dict[tuple[str, str], list[int]],
    equation_statement_registry: dict[str, list[int]],
    *,
    bbox_index: dict[str, Any] | None,
    link_equation_bboxes: bool,
    bbox_near_window: int,
    bbox_global_fallback: bool,
    bbox_anchor_topk: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    stats = {
        "references_total": 0,
        "absolute_references_total": 0,
        "absolute_references_resolved": 0,
        "absolute_references_unresolved": 0,
        "equation_references_total": 0,
        "equation_references_linked_statement": 0,
        "equation_references_linked_bbox_only": 0,
        "equation_references_unresolved": 0,
        "equation_labels_total": 0,
        "equation_labels_matched_near_bbox": 0,
        "equation_labels_matched_global_bbox": 0,
        "equation_labels_matched_statement_fallback": 0,
        "equation_labels_unmatched": 0,
        "analysis_success_total": 0,
        "analysis_citation_total": 0,
        "analysis_failure_total": 0,
        "resolution_method_counts": defaultdict(int),
        "unresolved_resolution_method_counts": defaultdict(int),
        "programmatic_reference_total": 0,
        "structured_comparable_reference_total": 0,
        "exact_match_total": 0,
        "same_type_wrong_locator_total": 0,
        "same_locator_wrong_type_total": 0,
        "ambiguous_total": 0,
        "structured_only_total": 0,
        "programmatic_only_total": 0,
    }
    analysis_by_kind: dict[str, dict[str, int]] = defaultdict(
        lambda: {"success": 0, "citation": 0, "failure": 0}
    )
    unresolved: list[dict[str, Any]] = []

    statement_norms = {
        statement["index"]: normalize_statement_text(statement.get("statement", ""))
        for statement in statements
    }
    anchor_cache: dict[int, list[dict[str, Any]]] = {}

    for statement in statements:
        references = statement.get("references")
        if not isinstance(references, list):
            continue

        updated_references: list[Any] = []
        for ref in references:
            if not isinstance(ref, dict):
                stats["references_total"] += 1
                updated_references.append(ref)
                continue

            variants = _expand_reference_variants(ref)
            for variant in variants:
                stats["references_total"] += 1
                ref_copy = dict(variant)
                enrich_reference_classification(ref_copy)

                kind = ref_copy.get("kind")
                if isinstance(kind, str):
                    kind_key = kind.lower().strip()
                else:
                    kind_key = "unknown"

                if kind_key == "semantic":
                    _resolve_semantic_reference(
                        ref_copy,
                        statement=statement,
                        statements=statements,
                        registry=registry,
                    )
                elif kind_key != "absolute":
                    ref_copy.setdefault("resolution_method", "non_absolute_unresolved")
                    ref_copy.setdefault("resolution_confidence", "low")

                if kind_key != "absolute":
                    method = ref_copy.get("resolution_method")
                    if isinstance(method, str) and method:
                        stats["resolution_method_counts"][method] += 1
                        if not _normalize_resolved_indices(ref_copy):
                            stats["unresolved_resolution_method_counts"][method] += 1
                    status = _assign_analysis_status(ref_copy)
                    stats[f"analysis_{status}_total"] += 1
                    if kind_key in {"absolute", "semantic", "relative"}:
                        analysis_by_kind[kind_key][status] += 1
                    updated_references.append(ref_copy)
                    continue

                stats["absolute_references_total"] += 1
                _resolve_primary_absolute_reference(
                    ref_copy,
                    statement=statement,
                    statements=statements,
                    registry=registry,
                )

                if ref_copy.get("equation_reference") and link_equation_bboxes:
                    parsed_type, _ = parse_absolute_reference(
                        ref_copy.get("raw"),
                        normalize_type_fn=normalize_type,
                        normalize_reference_label_fn=normalize_reference_label,
                    )
                    prefer_statement_target = bool(parsed_type or normalize_reference_label(ref_copy.get("target")))
                    linked_indices = _link_equation_reference(
                        ref_copy,
                        statement=statement,
                        statements=statements,
                        statement_norms=statement_norms,
                        equation_statement_registry=equation_statement_registry,
                        bbox_index=bbox_index,
                        anchor_cache=anchor_cache,
                        bbox_near_window=bbox_near_window,
                        bbox_global_fallback=bbox_global_fallback,
                        bbox_anchor_topk=bbox_anchor_topk,
                        allow_statement_links=not prefer_statement_target,
                        stats=stats,
                    )

                    combined = set(_normalize_resolved_indices(ref_copy))
                    if not prefer_statement_target:
                        combined.update(linked_indices)
                    _set_resolved_from_indices(
                        ref_copy,
                        sorted(combined),
                        statement_index=statement["index"],
                        statements=statements,
                    )
                    equation_link = ref_copy.get("equation_link")
                    if (
                        prefer_statement_target
                        and not combined
                        and isinstance(equation_link, dict)
                        and equation_link.get("status") == "linked_bbox_only"
                    ):
                        _set_resolution_metadata(
                            ref_copy,
                            method="equation_fallback_rejected_statement_preferred",
                            confidence="low",
                            candidate_resolutions=ref_copy.get("candidate_resolutions"),
                            sub_locator=ref_copy.get("sub_locator"),
                        )

                final_indices = _normalize_resolved_indices(ref_copy)
                method = ref_copy.get("resolution_method")
                if isinstance(method, str) and method:
                    stats["resolution_method_counts"][method] += 1
                if final_indices:
                    stats["absolute_references_resolved"] += 1
                else:
                    stats["absolute_references_unresolved"] += 1
                    if isinstance(method, str) and method:
                        stats["unresolved_resolution_method_counts"][method] += 1
                    unresolved.append(
                        {
                            "part_file": statement.get("part_file"),
                            "part_statement_index": statement.get("part_statement_index"),
                            "index": statement.get("index"),
                            "raw": ref_copy.get("raw"),
                            "target": ref_copy.get("target"),
                            "resolution_method": ref_copy.get("resolution_method"),
                            "resolution_confidence": ref_copy.get("resolution_confidence"),
                            "candidate_resolutions": ref_copy.get("candidate_resolutions"),
                        }
                    )

                status = _assign_analysis_status(ref_copy)
                stats[f"analysis_{status}_total"] += 1
                analysis_by_kind["absolute"][status] += 1
                updated_references.append(ref_copy)

        statement["references"] = updated_references
        programmatic_refs, reference_audit = audit_references_for_statement(statement, updated_references)
        statement["programmatic_references"] = programmatic_refs
        statement["reference_audit"] = reference_audit
        for field_name in (
            "programmatic_reference_total",
            "structured_comparable_reference_total",
            "exact_match_total",
            "same_type_wrong_locator_total",
            "same_locator_wrong_type_total",
            "ambiguous_total",
            "structured_only_total",
            "programmatic_only_total",
        ):
            stats[field_name] += int(reference_audit.get(field_name, 0))

    for kind in ("absolute", "semantic", "relative"):
        analysis_by_kind.setdefault(kind, {"success": 0, "citation": 0, "failure": 0})
    stats["analysis_by_kind"] = analysis_by_kind
    return stats, unresolved


def resolve_directory(
    input_dir: Path,
    print_unresolved: bool = False,
    *,
    link_equation_bboxes: bool = True,
    bbox_near_window: int = 40,
    bbox_global_fallback: bool = True,
    bbox_anchor_topk: int = 3,
) -> dict[str, Any]:
    part_files = discover_part_files(input_dir)
    if not part_files:
        raise FileNotFoundError(f"No part files matching {PART_PATTERN!r} found in {input_dir}")

    statements, parts_processed, parts_skipped, source_files = load_flattened_statements(part_files)
    registry = build_statement_registry(statements)
    equation_statement_registry = build_equation_statement_registry(statements)
    bbox_index = load_bbox_index(source_files) if link_equation_bboxes else None

    stats, unresolved = resolve_references(
        statements,
        registry,
        equation_statement_registry,
        bbox_index=bbox_index,
        link_equation_bboxes=link_equation_bboxes,
        bbox_near_window=bbox_near_window,
        bbox_global_fallback=bbox_global_fallback,
        bbox_anchor_topk=bbox_anchor_topk,
    )

    absolute_total = stats["absolute_references_total"]
    references_total = stats["references_total"]
    resolution_rate = (
        round(stats["absolute_references_resolved"] / absolute_total, 6) if absolute_total else 0.0
    )
    analysis_success_rate = (
        round(stats["analysis_success_total"] / references_total, 6) if references_total else 0.0
    )
    analysis_citation_rate = (
        round(stats["analysis_citation_total"] / references_total, 6) if references_total else 0.0
    )
    analysis_failure_rate = (
        round(stats["analysis_failure_total"] / references_total, 6) if references_total else 0.0
    )
    analysis_by_kind_summary: dict[str, dict[str, float | int]] = {}
    raw_analysis_by_kind = stats.get("analysis_by_kind", {})
    for kind in ("absolute", "semantic", "relative"):
        kind_counts = raw_analysis_by_kind.get(kind, {"success": 0, "citation": 0, "failure": 0})
        kind_total = kind_counts["success"] + kind_counts["citation"] + kind_counts["failure"]
        analysis_by_kind_summary[kind] = {
            "total": kind_total,
            "success": kind_counts["success"],
            "citation": kind_counts["citation"],
            "failure": kind_counts["failure"],
            "success_rate": round(kind_counts["success"] / kind_total, 6) if kind_total else 0.0,
            "citation_rate": round(kind_counts["citation"] / kind_total, 6) if kind_total else 0.0,
            "failure_rate": round(kind_counts["failure"] / kind_total, 6) if kind_total else 0.0,
        }

    summary = {
        "input_dir": str(input_dir),
        "parts_processed": parts_processed,
        "parts_skipped": parts_skipped,
        "statements_total": len(statements),
        "references_total": references_total,
        "absolute_references_total": stats["absolute_references_total"],
        "absolute_references_resolved": stats["absolute_references_resolved"],
        "absolute_references_unresolved": stats["absolute_references_unresolved"],
        "resolution_rate": resolution_rate,
        "analysis_success_total": stats["analysis_success_total"],
        "analysis_citation_total": stats["analysis_citation_total"],
        "analysis_failure_total": stats["analysis_failure_total"],
        "analysis_success_rate": analysis_success_rate,
        "analysis_citation_rate": analysis_citation_rate,
        "analysis_failure_rate": analysis_failure_rate,
        "analysis_by_kind": analysis_by_kind_summary,
        "equation_references_total": stats["equation_references_total"],
        "equation_references_linked_statement": stats["equation_references_linked_statement"],
        "equation_references_linked_bbox_only": stats["equation_references_linked_bbox_only"],
        "equation_references_unresolved": stats["equation_references_unresolved"],
        "equation_labels_total": stats["equation_labels_total"],
        "equation_labels_matched_near_bbox": stats["equation_labels_matched_near_bbox"],
        "equation_labels_matched_global_bbox": stats["equation_labels_matched_global_bbox"],
        "equation_labels_matched_statement_fallback": stats[
            "equation_labels_matched_statement_fallback"
        ],
        "equation_labels_unmatched": stats["equation_labels_unmatched"],
        "programmatic_reference_total": stats["programmatic_reference_total"],
        "structured_comparable_reference_total": stats["structured_comparable_reference_total"],
        "exact_match_total": stats["exact_match_total"],
        "same_type_wrong_locator_total": stats["same_type_wrong_locator_total"],
        "same_locator_wrong_type_total": stats["same_locator_wrong_type_total"],
        "ambiguous_total": stats["ambiguous_total"],
        "structured_only_total": stats["structured_only_total"],
        "programmatic_only_total": stats["programmatic_only_total"],
        "resolution_method_counts": dict(sorted(stats["resolution_method_counts"].items())),
        "unresolved_resolution_method_counts": dict(sorted(stats["unresolved_resolution_method_counts"].items())),
        "bbox_index_loaded": bool(bbox_index),
    }

    if print_unresolved and unresolved:
        print("Unresolved absolute references:")
        for item in unresolved:
            print(
                f"  part={item['part_file']} stmt_local={item['part_statement_index']} "
                f"idx={item['index']} raw={item['raw']!r} target={item['target']!r}"
            )

    return {"statements": statements, "summary": summary}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resolve references across GLM-5 part JSON files for one paper."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to one paper's llm_output/GLM-5 directory containing *_part_*.json files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: <input>/resolved_statements.json).",
    )
    parser.add_argument(
        "--print-unresolved",
        action="store_true",
        help="Print unresolved absolute references after resolution.",
    )
    parser.add_argument(
        "--link-equation-bboxes",
        action="store_true",
        default=True,
        help="Enable second-stage equation linking via bbox artifacts (default: enabled).",
    )
    parser.add_argument(
        "--no-link-equation-bboxes",
        action="store_false",
        dest="link_equation_bboxes",
        help="Disable equation linking via bbox artifacts.",
    )
    parser.add_argument(
        "--bbox-near-window",
        type=int,
        default=40,
        help="Near-search window in global bbox block distance (default: 40).",
    )
    parser.add_argument(
        "--no-bbox-global-fallback",
        action="store_true",
        help="Disable global bbox fallback when no near equation tag is found.",
    )
    parser.add_argument(
        "--bbox-anchor-topk",
        type=int,
        default=3,
        help="Maximum number of statement anchor bbox candidates to retain (default: 3).",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    input_dir = args.input.resolve()
    if not input_dir.exists() or not input_dir.is_dir():
        logger.error("Input directory not found or not a directory: %s", input_dir)
        return 1

    output_path = args.output.resolve() if args.output else input_dir / "resolved_statements.json"

    try:
        result = resolve_directory(
            input_dir,
            print_unresolved=args.print_unresolved,
            link_equation_bboxes=args.link_equation_bboxes,
            bbox_near_window=max(1, args.bbox_near_window),
            bbox_global_fallback=not args.no_bbox_global_fallback,
            bbox_anchor_topk=max(1, args.bbox_anchor_topk),
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    except Exception as exc:  # pragma: no cover - defensive CLI guard
        logger.error("Failed to resolve references: %s", exc)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = result["summary"]
    print(f"Wrote: {output_path}")
    print(
        "Summary:"
        f" parts_processed={summary['parts_processed']}"
        f" parts_skipped={summary['parts_skipped']}"
        f" statements_total={summary['statements_total']}"
        f" references_total={summary['references_total']}"
        f" absolute_references_total={summary['absolute_references_total']}"
        f" resolved={summary['absolute_references_resolved']}"
        f" unresolved={summary['absolute_references_unresolved']}"
        f" resolution_rate={summary['resolution_rate']}"
        f" analysis_success={summary['analysis_success_total']}"
        f" analysis_citation={summary['analysis_citation_total']}"
        f" analysis_failure={summary['analysis_failure_total']}"
        f" equation_refs={summary['equation_references_total']}"
        f" eq_linked_stmt={summary['equation_references_linked_statement']}"
        f" eq_linked_bbox_only={summary['equation_references_linked_bbox_only']}"
        f" eq_unresolved={summary['equation_references_unresolved']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
