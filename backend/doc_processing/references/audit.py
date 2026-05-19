from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from rapidfuzz import fuzz

from doc_processing.latex_utils.references.expansion import expand_grouped_reference
from doc_processing.latex_utils.references.mentions import (
    TEXTUAL_LABEL_TOKEN,
    extract_references_from_text,
)
from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical as normalize_reference_label,
    normalize_type,
)
from doc_processing.latex_utils.references.parsing import (
    BRACKET_GROUP_RE,
    extract_citation_token,
    parse_absolute_reference,
    parse_citation_groups,
)
from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.latex_utils.references.semantics import (
    enrich_reference_classification,
    merge_citation_items,
    parse_citation_statement_details,
)
from doc_processing.latex_utils.statements.types import ABSOLUTE_TYPE_GROUP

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
REF_MATCH_AMBIG_MIN_COMPOSITE = 78.0
REF_MATCH_AMBIG_MIN_EDIT = 72.0
REF_MATCH_HIGH_MIN_COMPOSITE = 88.0
REF_MATCH_HIGH_MIN_EDIT = 82.0
REF_MATCH_MARGIN_MIN = 8.0
REF_MATCH_EDIT_WEIGHT = 0.45
REF_MATCH_PARTIAL_WEIGHT = 0.20
REF_MATCH_PREFIX_WEIGHT = 0.35


@dataclass(frozen=True, slots=True)
class ReferenceFuzzyWeights:
    edit: float = REF_MATCH_EDIT_WEIGHT
    partial: float = REF_MATCH_PARTIAL_WEIGHT
    prefix: float = REF_MATCH_PREFIX_WEIGHT


@dataclass(frozen=True, slots=True)
class ReferenceFuzzyConfig:
    ambig_min_composite: float = REF_MATCH_AMBIG_MIN_COMPOSITE
    ambig_min_edit: float = REF_MATCH_AMBIG_MIN_EDIT
    high_min_composite: float = REF_MATCH_HIGH_MIN_COMPOSITE
    high_min_edit: float = REF_MATCH_HIGH_MIN_EDIT
    margin_min: float = REF_MATCH_MARGIN_MIN
    composite_weights: ReferenceFuzzyWeights = ReferenceFuzzyWeights()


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
    expanded_refs = expand_grouped_reference(ref)
    if len(expanded_refs) > 1:
        identities: list[dict[str, Any]] = []
        for atomic_ref in expanded_refs:
            atomic_copy = dict(atomic_ref)
            if atomic_copy.get("equation_reference") and isinstance(
                atomic_copy.get("target"), str
            ):
                atomic_copy["equation_labels"] = [atomic_copy["target"]]
            _annotate_programmatic_reference_identity(atomic_copy)
            identities.extend(_ref_programmatic_identities(atomic_copy))
        return identities

    citation_items = ref.get("citation_items")
    normalized_citation_items: list[str] = []
    if isinstance(citation_items, list):
        normalized_citation_items = sorted(
            {str(item).strip() for item in citation_items if str(item).strip()}
        )

    citation_type = normalize_type(ref.get("citation_statement_type"))
    citation_locator = normalize_reference_label(
        ref.get("citation_statement_number") or ref.get("citation_locator")
    )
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

        extracted_refs = extract_references_from_text(
            text, reference_policy=PROGRAMMATIC_REFERENCE_POLICY
        )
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
                ref_copy.get("citation")
                if isinstance(ref_copy.get("citation"), str)
                else None,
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


def _single_segment_numeric_typo(
    left_segments: list[str], right_segments: list[str]
) -> tuple[bool, int | None, int | None]:
    if len(left_segments) != len(right_segments) or not left_segments:
        return False, None, None
    differing_positions = [
        idx
        for idx, (left_segment, right_segment) in enumerate(
            zip(left_segments, right_segments)
        )
        if left_segment != right_segment
    ]
    if len(differing_positions) != 1:
        return False, None, None
    position = differing_positions[0]
    left_segment = left_segments[position]
    right_segment = right_segments[position]
    if not (left_segment.isdigit() and right_segment.isdigit()):
        return False, position, None
    return (
        abs(int(left_segment) - int(right_segment)) == 1,
        position,
        abs(int(left_segment) - int(right_segment)),
    )


def _locator_similarity(
    left: str | None,
    right: str | None,
    composite_weights: ReferenceFuzzyWeights | None = None,
) -> dict[str, Any]:
    composite_weights = composite_weights or ReferenceFuzzyWeights()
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
    single_segment_numeric_typo, differing_segment_position, differing_segment_delta = (
        _single_segment_numeric_typo(
            left_segments,
            right_segments,
        )
    )

    composite = (
        composite_weights.edit * edit_ratio
        + composite_weights.partial * partial_ratio
        + composite_weights.prefix * prefix_segment_ratio
    )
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


def _is_wrong_type_candidate(
    structured_entry: dict[str, Any], programmatic_entry: dict[str, Any]
) -> bool:
    return (
        structured_entry.get("category") == "statement"
        and programmatic_entry.get("category") == "statement"
        and structured_entry.get("locator") == programmatic_entry.get("locator")
        and structured_entry.get("statement_type")
        != programmatic_entry.get("statement_type")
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
    fuzzy_config: ReferenceFuzzyConfig | None = None,
) -> dict[str, Any] | None:
    fuzzy_config = fuzzy_config or ReferenceFuzzyConfig()
    if _compatible_partition_key(structured_entry) != _compatible_partition_key(
        programmatic_entry
    ):
        return None
    if structured_entry.get("signature") == programmatic_entry.get("signature"):
        return None

    score = _locator_similarity(
        structured_entry.get("locator"),
        programmatic_entry.get("locator"),
        fuzzy_config.composite_weights,
    )
    if (
        score["composite"] < fuzzy_config.ambig_min_composite
        or score["effective_edit_ratio"] < fuzzy_config.ambig_min_edit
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


def _annotate_edge_confidence(
    edges: list[dict[str, Any]],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
) -> None:
    fuzzy_config = fuzzy_config or ReferenceFuzzyConfig()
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
            structured_bucket[1]["score"]["composite"]
            if len(structured_bucket) > 1
            else None
        )
        programmatic_runner_up = (
            programmatic_bucket[1]["score"]["composite"]
            if len(programmatic_bucket) > 1
            else None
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
        same_parent_context = (
            edge["score"]["common_prefix_segments"] >= max_segment_count - 1
        )
        edge["high_confidence"] = (
            edge["score"]["composite"] >= fuzzy_config.high_min_composite
            and edge["score"]["effective_edit_ratio"] >= fuzzy_config.high_min_edit
            and structured_margin >= fuzzy_config.margin_min
            and programmatic_margin >= fuzzy_config.margin_min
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
    choice: list[list[tuple[str, int, int] | None]] = [
        [None] * (cols + 1) for _ in range(rows + 1)
    ]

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
        "programmatic_identities": [
            entry["signature"] for entry in programmatic_entries
        ],
        "candidate_pairs": candidate_pairs,
    }


def _ordered_fuzzy_partition_match(
    structured_entries: list[dict[str, Any]],
    programmatic_entries: list[dict[str, Any]],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    fuzzy_config = fuzzy_config or ReferenceFuzzyConfig()
    edges: list[dict[str, Any]] = []
    for structured_index, structured_entry in enumerate(structured_entries):
        for programmatic_index, programmatic_entry in enumerate(programmatic_entries):
            edge = _build_locator_edge(
                structured_index,
                programmatic_index,
                structured_entry,
                programmatic_entry,
                fuzzy_config,
            )
            if edge is not None:
                edges.append(edge)

    if not edges:
        return structured_entries, programmatic_entries, [], []

    _annotate_edge_confidence(edges, fuzzy_config)
    high_confidence_lookup = {
        (edge["structured_index"], edge["programmatic_index"]): edge
        for edge in edges
        if edge["high_confidence"]
    }
    matched_pairs = _run_ordered_match_dp(
        structured_entries, programmatic_entries, high_confidence_lookup
    )

    used_structured = {left for left, _ in matched_pairs}
    used_programmatic = {right for _, right in matched_pairs}
    mismatches = [
        _mismatch_record(
            issue_type="same_type_wrong_locator",
            structured_entry=structured_entries[left],
            programmatic_entry=programmatic_entries[right],
            match_confidence="high",
            match_score=high_confidence_lookup[(left, right)]["score"],
            structured_best_alternative_margin=high_confidence_lookup[(left, right)][
                "structured_best_alternative_margin"
            ],
            programmatic_best_alternative_margin=high_confidence_lookup[(left, right)][
                "programmatic_best_alternative_margin"
            ],
        )
        for left, right in sorted(matched_pairs)
    ]

    leftover_structured = [
        entry
        for idx, entry in enumerate(structured_entries)
        if idx not in used_structured
    ]
    leftover_programmatic = [
        entry
        for idx, entry in enumerate(programmatic_entries)
        if idx not in used_programmatic
    ]

    leftover_structured_map = {
        idx: position
        for position, (idx, _) in enumerate(
            (
                item
                for item in enumerate(structured_entries)
                if item[0] not in used_structured
            )
        )
    }
    leftover_programmatic_map = {
        idx: position
        for position, (idx, _) in enumerate(
            (
                item
                for item in enumerate(programmatic_entries)
                if item[0] not in used_programmatic
            )
        )
    }

    eligible_edges = [
        edge
        for edge in edges
        if edge["structured_index"] not in used_structured
        and edge["programmatic_index"] not in used_programmatic
    ]

    if not eligible_edges:
        return leftover_structured, leftover_programmatic, mismatches, []

    graph: dict[tuple[str, int], set[tuple[str, int]]] = defaultdict(set)
    for edge in eligible_edges:
        left_node = ("s", edge["structured_index"])
        right_node = ("p", edge["programmatic_index"])
        graph[left_node].add(right_node)
        graph[right_node].add(left_node)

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
            stack.extend(
                neighbor for neighbor in graph[current] if neighbor not in visited
            )

        structured_component_indices = sorted(
            idx for side, idx in component_nodes if side == "s"
        )
        programmatic_component_indices = sorted(
            idx for side, idx in component_nodes if side == "p"
        )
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
                        "structured_identity": structured_entries[structured_index][
                            "signature"
                        ],
                        "programmatic_identity": programmatic_entries[
                            programmatic_index
                        ]["signature"],
                        "score": edge["score"],
                        "high_confidence": edge["high_confidence"],
                        "structured_best_alternative_margin": round(
                            edge["structured_best_alternative_margin"], 4
                        ),
                        "programmatic_best_alternative_margin": round(
                            edge["programmatic_best_alternative_margin"], 4
                        ),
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
        if idx
        not in {
            leftover_structured_map[src_idx]
            for src_idx in ambiguous_structured_indices
            if src_idx in leftover_structured_map
        }
    ]
    final_programmatic = [
        entry
        for idx, entry in enumerate(leftover_programmatic)
        if idx
        not in {
            leftover_programmatic_map[src_idx]
            for src_idx in ambiguous_programmatic_indices
            if src_idx in leftover_programmatic_map
        }
    ]

    return final_structured, final_programmatic, mismatches, ambiguity_records


def _ordered_fuzzy_match(
    structured_entries: list[dict[str, Any]],
    programmatic_entries: list[dict[str, Any]],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    fuzzy_config = fuzzy_config or ReferenceFuzzyConfig()
    partitioned_structured: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(
        list
    )
    partitioned_programmatic: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(
        list
    )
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
    all_partition_keys = sorted(
        set(partitioned_structured) | set(partitioned_programmatic)
    )
    for partition_key in all_partition_keys:
        partition_structured = partitioned_structured.get(partition_key, [])
        partition_programmatic = partitioned_programmatic.get(partition_key, [])
        if not partition_structured:
            remaining_programmatic.extend(partition_programmatic)
            continue
        if not partition_programmatic:
            remaining_structured.extend(partition_structured)
            continue

        (
            leftover_structured,
            leftover_programmatic,
            partition_mismatches,
            partition_ambiguities,
        ) = _ordered_fuzzy_partition_match(
            partition_structured, partition_programmatic, fuzzy_config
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
                if programmatic_entry.get("statement_type") == structured_entry.get(
                    "statement_type"
                ) and programmatic_entry.get("locator") != structured_entry.get(
                    "locator"
                ):
                    match_index = idx
                    break
            elif issue_type == "same_locator_wrong_type":
                if programmatic_entry.get("locator") == structured_entry.get(
                    "locator"
                ) and programmatic_entry.get("statement_type") != structured_entry.get(
                    "statement_type"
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
    fuzzy_config: ReferenceFuzzyConfig | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fuzzy_config = fuzzy_config or ReferenceFuzzyConfig()
    programmatic_refs = _extract_programmatic_references(statement)
    structured_entries = _expand_comparable_entries(
        structured_refs, origin="structured"
    )
    programmatic_entries = _expand_comparable_entries(
        programmatic_refs, origin="programmatic"
    )

    remaining_structured, remaining_programmatic, exact_matches = (
        _consume_exact_matches(
            structured_entries,
            programmatic_entries,
        )
    )
    remaining_structured, remaining_programmatic, wrong_type = (
        _pair_same_locator_wrong_type(
            remaining_structured,
            remaining_programmatic,
        )
    )
    remaining_structured, remaining_programmatic, wrong_locator, ambiguities = (
        _ordered_fuzzy_match(
            remaining_structured,
            remaining_programmatic,
            fuzzy_config,
        )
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
