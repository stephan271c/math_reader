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
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Allow direct execution (`python scripts/pipeline/s05_postprocess/resolve_statement_references.py`)
# by ensuring
# the repository root is importable.
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verify_gold_set.normalize import normalize_statement_text
from verify_gold_set.scoring import score_statements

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

TYPE_ALIASES: dict[str, str] = {
    "definition": "definition",
    "def": "definition",
    "notation": "notation",
    "assumption": "assumption",
    "assump": "assumption",
    "algorithm": "algorithm",
    "alg": "algorithm",
    "example": "example",
    "exercise": "exercise",
    "problem": "problem",
    "prob": "problem",
    "remark": "remark",
    "rem": "remark",
    "observation": "observation",
    "obs": "observation",
    "lemma": "lemma",
    "lem": "lemma",
    "proposition": "proposition",
    "prop": "proposition",
    "theorem": "theorem",
    "thm": "theorem",
    "corollary": "corollary",
    "cor": "corollary",
    "coro": "corollary",
    "conjecture": "conjecture",
    "conj": "conjecture",
    "claim": "claim",
}

ABSOLUTE_TYPE_GROUP = "|".join(sorted(TYPE_ALIASES.keys(), key=len, reverse=True))
ABSOLUTE_REFERENCE_RE = re.compile(
    rf"\b(?P<type>{ABSOLUTE_TYPE_GROUP})(?:s)?\b"
    r"\.?"
    r"(?:\s+(?:no\.?|number))?"
    r"\s*[:#]?\s*"
    r"[\(\[]?\s*"
    r"(?P<label>"
    r"[A-Za-z]?\d+(?:\.(?:\d+|[A-Za-z]|\([A-Za-z]\)))*(?:[A-Za-z])?"
    r"|[A-Za-z]\.\d+(?:\.(?:\d+|[A-Za-z]|\([A-Za-z]\)))*(?:[A-Za-z])?"
    r")"
    r"\s*[\)\]]?",
    re.IGNORECASE,
)

PART_PATTERN = "*_part_*.json"
SIMPLE_NUMERIC_CITATION_RE = re.compile(r"^\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]$")
PURE_CITATION_RE = re.compile(r"^\[\s*([^\]]+)\s*\]$")
BRACKET_GROUP_RE = re.compile(r"\[([^\]]+)\]")
EQUATION_PAREN_SEGMENT_RE = re.compile(r"\(\s*([A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)\s*\)")
EQUATION_SUFFIX_STYLE_RE = re.compile(
    r"^\s*\(\s*[A-Za-z]?\d+(?:\.\d+)+\s*\)\s*\(\s*(?:[ivxlcdm]+|[a-z])\s*\)\s*$",
    re.IGNORECASE,
)
EQUATION_STYLE_RE = re.compile(
    r"^\s*(?:Eq(?:uation)?\.?\s*)?"
    r"\(\s*[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*\s*\)"
    r"(?:\s*(?:,|and|-)\s*\(\s*[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*\s*\))*\s*$",
    re.IGNORECASE,
)
ASSUMPTION_BLOCK_RE = re.compile(r"^\s*assumptions?\b(?P<body>.*)$", re.IGNORECASE)
ASSUMPTION_RANGE_RE = re.compile(r"(?P<start>\d+)\s*-\s*(?P<end>\d+)")
TAG_RE = re.compile(r"\\tag\s*\{([^}]+)\}")
PAREN_BBOX_EQ_RE = re.compile(r"\(\s*([A-Za-z]?\d+(?:\.\d+)+)\s*\)")
SUBITEM_TRAILING_RE = re.compile(r"(?:\.\(\s*[a-zivxlcdm]+\s*\)|\(\s*[a-zivxlcdm]+\s*\))$", re.IGNORECASE)
TYPE_KEYWORD_RE = re.compile(rf"\b(?P<type>{ABSOLUTE_TYPE_GROUP})\b", re.IGNORECASE)
TYPE_WITH_LABEL_RE = re.compile(
    rf"\b(?P<type>{ABSOLUTE_TYPE_GROUP})\b\.?"
    r"(?:\s+(?:no\.?|number))?"
    r"\s*[:#]?\s*"
    r"[\(\[]?\s*"
    r"(?P<label>[A-Za-z]?\d+(?:\.\d+)*(?:\([a-zivxlcdm]+\))?|[A-Za-z]\.\d+(?:\.\d+)*)",
    re.IGNORECASE,
)
LOCATOR_TOKEN_RE = re.compile(r"^[A-Za-z]?\d+(?:\.\d+)*(?:\([a-zivxlcdm]+\))?$", re.IGNORECASE)
MATHY_CONTENT_RE = re.compile(
    r"(?:\\tag\s*\{|\\begin\{|\\frac|\\sum|\\int|\\left|\\right|\$\$|[=+\-*/^_])",
    re.IGNORECASE,
)

ANCHOR_TOKEN_SET_MIN = 88.0
ANCHOR_PARTIAL_MIN = 92.0
ANCHOR_FALLBACK_COMPOSITE_MIN = 70.0
ASSOC_TOKEN_SET_MIN = 72.0
ASSOC_PARTIAL_MIN = 86.0
ASSOC_COMPOSITE_MIN = 75.0


def normalize_type(raw_type: Any) -> str | None:
    if not isinstance(raw_type, str):
        return None
    compact = re.sub(r"[^a-z]", "", raw_type.lower())
    if not compact:
        return None
    if compact in TYPE_ALIASES:
        return TYPE_ALIASES[compact]
    if compact.endswith("s"):
        singular = compact[:-1]
        if singular in TYPE_ALIASES:
            return TYPE_ALIASES[singular]
    return None


def normalize_label(raw_label: Any) -> str | None:
    if raw_label is None:
        return None
    text = str(raw_label).strip()
    if not text:
        return None
    text = text.strip("()[]{}")
    text = re.sub(r"\s+", "", text)
    if not text:
        return None
    return text.lower()


def normalize_reference_label(raw_label: Any) -> str | None:
    normalized = normalize_label(raw_label)
    if not normalized:
        return None

    current = normalized
    while True:
        candidate = SUBITEM_TRAILING_RE.sub("", current).rstrip(".")
        if candidate == current:
            break
        current = candidate

    return current or None


def parse_absolute_reference(raw_text: Any) -> tuple[str | None, str | None]:
    if not isinstance(raw_text, str):
        return None, None
    match = ABSOLUTE_REFERENCE_RE.search(raw_text)
    if not match:
        return None, None
    parsed_type = normalize_type(match.group("type"))
    parsed_label = normalize_reference_label(match.group("label"))
    return parsed_type, parsed_label


def extract_bracket_groups(raw_text: Any) -> list[str]:
    if not isinstance(raw_text, str):
        return []
    return [match.group(1).strip() for match in BRACKET_GROUP_RE.finditer(raw_text)]


def _is_citation_id_token(token: str) -> bool:
    stripped = token.strip()
    if not stripped:
        return False
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9-]*|\d+", stripped))


def _is_locator_token(token: str) -> bool:
    stripped = token.strip()
    if not stripped:
        return False
    if LOCATOR_TOKEN_RE.fullmatch(stripped):
        return True
    return bool(
        TYPE_WITH_LABEL_RE.search(stripped)
        or re.search(rf"\b(?:{ABSOLUTE_TYPE_GROUP})\b", stripped, re.IGNORECASE)
    )


def parse_citation_groups(raw_text: Any) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for payload in extract_bracket_groups(raw_text):
        tokens = [token.strip() for token in payload.split(",") if token.strip()]
        if not tokens:
            continue

        citation_items: list[str] = []
        locator_tokens: list[str] = []
        first = tokens[0]
        if _is_citation_id_token(first):
            citation_items.append(first)
        else:
            locator_tokens.append(first)

        for token in tokens[1:]:
            if token.isdigit() and first.isdigit():
                citation_items.append(token)
            elif _is_locator_token(token):
                locator_tokens.append(token)
            elif _is_citation_id_token(token):
                citation_items.append(token)
            else:
                locator_tokens.append(token)

        groups.append(
            {
                "payload": payload,
                "citation_items": citation_items,
                "locator_text": ", ".join(locator_tokens) if locator_tokens else None,
            }
        )

    return groups


def extract_citation_token(raw_text: Any, citation: Any) -> str | None:
    if isinstance(citation, str) and citation.strip():
        return citation.strip()
    groups = parse_citation_groups(raw_text)
    if not groups:
        return None
    first_payload = groups[0].get("payload")
    return f"[{first_payload}]" if isinstance(first_payload, str) else None


def parse_assumption_labels(raw_text: Any) -> list[str]:
    if not isinstance(raw_text, str):
        return []
    match = ASSUMPTION_BLOCK_RE.match(raw_text)
    if not match:
        return []
    body = match.group("body")
    if not body:
        return []

    labels: list[str] = []
    seen: set[str] = set()
    body_work = body
    for range_match in ASSUMPTION_RANGE_RE.finditer(body):
        start = int(range_match.group("start"))
        end = int(range_match.group("end"))
        if end >= start and (end - start) <= 200:
            for value in range(start, end + 1):
                label = str(value)
                if label not in seen:
                    seen.add(label)
                    labels.append(label)
        body_work = body_work.replace(range_match.group(0), " ")

    for number in re.findall(r"\b\d+\b", body_work):
        label = number.lstrip("0") or "0"
        if label not in seen:
            seen.add(label)
            labels.append(label)

    return labels


def parse_equation_labels(raw_text: Any) -> list[str]:
    if not isinstance(raw_text, str):
        return []
    text = raw_text.strip()
    labels: list[str] = []
    seen: set[str] = set()
    for segment in EQUATION_PAREN_SEGMENT_RE.findall(text):
        normalized = normalize_reference_label(segment)
        if not normalized:
            continue
        if not re.fullmatch(r"[A-Za-z]?\d+(?:\.\d+)+", normalized, re.IGNORECASE):
            continue
        if normalized and normalized not in seen:
            seen.add(normalized)
            labels.append(normalized)

    if not labels:
        return []

    if EQUATION_STYLE_RE.match(text) or EQUATION_SUFFIX_STYLE_RE.match(text):
        return labels
    if re.search(r"\bEq(?:uation)?\b", text, re.IGNORECASE):
        return labels
    if re.fullmatch(r"\s*(?:\(\s*[A-Za-z]?\d+(?:\.\d+)+\s*\)\s*)+", text):
        return labels
    if re.search(r"^\s*\(\s*[A-Za-z]?\d+(?:\.\d+)+\s*\)\s*[)\]\.:,;]*\s*$", text):
        return labels
    if re.search(r"\(\s*[A-Za-z]?\d+(?:\.\d+)+\s*\)\s*\(\s*[a-zivxlcdm]+\s*\)", text, re.IGNORECASE):
        return labels

    # Conservative fallback for "left side of (x.y)"-style mentions.
    if len(labels) == 1 and re.search(r"\(\s*[A-Za-z]?\d+(?:\.\d+)+\s*\)", text):
        return labels

    return []


def _extract_locator_from_group(group: dict[str, Any]) -> str | None:
    locator_text = group.get("locator_text")
    if not isinstance(locator_text, str) or not locator_text.strip():
        return None
    stripped = locator_text.strip()
    typed_match = TYPE_WITH_LABEL_RE.search(stripped)
    if typed_match:
        return normalize_reference_label(typed_match.group("label"))
    if LOCATOR_TOKEN_RE.fullmatch(stripped):
        return normalize_reference_label(stripped)
    return None


def parse_pure_citation(raw_text: Any) -> list[str]:
    if not isinstance(raw_text, str):
        return []
    match = PURE_CITATION_RE.match(raw_text.strip())
    if not match:
        return []
    payload = match.group(1)
    parts = [part.strip() for part in payload.split(",")]
    return [part for part in parts if part]


def _citation_numeric_indices(citation: Any) -> set[str]:
    if not isinstance(citation, str):
        return set()
    match = SIMPLE_NUMERIC_CITATION_RE.match(citation.strip())
    if not match:
        return set()
    return {token.strip().lower() for token in match.group(1).split(",")}


def should_skip_semantic_citation_parse(
    raw_text: Any,
    citation: Any,
    parsed_label: str | None,
) -> bool:
    if not isinstance(raw_text, str) or not parsed_label:
        return False
    if not re.fullmatch(r"\d+", parsed_label):
        return False

    citation_indices = _citation_numeric_indices(citation)
    if parsed_label not in citation_indices:
        return False

    type_before_bracket_pattern = re.compile(
        rf"\b(?:{ABSOLUTE_TYPE_GROUP})\b\.?\s*\[\s*{re.escape(parsed_label)}(?:\s*,\s*\d+)*\s*\]",
        re.IGNORECASE,
    )
    return bool(type_before_bracket_pattern.search(raw_text))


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

    cited_type, cited_number = parse_absolute_reference(raw_text)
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
            locator = _extract_locator_from_group(citation_groups[0])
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

    if isinstance(citation_value, str) and citation_value.strip():
        match = PURE_CITATION_RE.match(citation_value.strip())
        if match:
            for token in [part.strip() for part in match.group(1).split(",") if part.strip()]:
                if token not in seen:
                    seen.add(token)
                    items.append(token)
    return items


def enrich_reference_classification(ref_copy: dict[str, Any]) -> None:
    raw_text = ref_copy.get("raw")

    equation_labels = parse_equation_labels(raw_text)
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
        existing_items = parse_pure_citation(raw_text)

    citation_items = _merge_citation_items(existing_items, citation_groups, ref_copy.get("citation"))
    if citation_items:
        ref_copy["citation_reference"] = True
        ref_copy["citation_items"] = citation_items

    citation_token = extract_citation_token(raw_text, ref_copy.get("citation"))
    if citation_token and "citation" not in ref_copy:
        ref_copy["citation"] = citation_token
    details = _parse_citation_statement_details(raw_text, citation_token, citation_groups)
    for key, value in details.items():
        ref_copy[key] = value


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


def _score_dict(scores: Any) -> dict[str, float]:
    return {
        "token_set_ratio": round(float(scores.token_set_ratio), 4),
        "token_ratio": round(float(scores.token_ratio), 4),
        "partial_ratio": round(float(scores.partial_ratio), 4),
        "composite": round(float(scores.composite), 4),
        "len_ratio": round(float(scores.len_ratio), 4),
        "token_recall": round(float(scores.token_recall), 4),
        "token_precision": round(float(scores.token_precision), 4),
    }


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
                candidate = {
                    "page_index": page_index,
                    "start_global_block_index": span_indices[0],
                    "end_global_block_index": span_indices[-1],
                    "anchor_global_block_index": span_indices[0],
                    "match_score": _score_dict(scores),
                    "bbox_refs": [
                        _bbox_snapshot(
                            block,
                            matched_equation_label="anchor",
                            distance_to_anchor=0,
                            match_score=_score_dict(scores),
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
            accepted.append((statement_index, _score_dict(scores)))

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
            if fallback_indices:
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
    parsed_type, parsed_label_from_raw = parse_absolute_reference(ref_copy.get("raw"))
    target_label = normalize_reference_label(ref_copy.get("target"))

    selected_labels: list[str] = []
    if target_label:
        selected_labels = [target_label]
    elif parsed_type == "assumption":
        assumption_labels = [normalize_label(lbl) for lbl in parse_assumption_labels(ref_copy.get("raw"))]
        selected_labels = [lbl for lbl in assumption_labels if lbl]
    elif parsed_label_from_raw:
        selected_labels = [parsed_label_from_raw]

    resolved_indices: list[int] = []
    seen_indices: set[int] = set()
    if parsed_type and selected_labels:
        for label in selected_labels:
            key = (parsed_type, label)
            candidates = registry.get(key, [])
            chosen = choose_nearest_candidate(statement["index"], candidates)
            if chosen is not None and chosen not in seen_indices:
                seen_indices.add(chosen)
                resolved_indices.append(chosen)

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


def _should_expand_multi_citation(raw_text: Any) -> bool:
    if not isinstance(raw_text, str):
        return False
    matches = list(BRACKET_GROUP_RE.finditer(raw_text))
    if len(matches) < 2:
        return False
    residue = BRACKET_GROUP_RE.sub(" ", raw_text)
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

                if kind_key != "absolute":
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
                        stats=stats,
                    )

                    combined = set(_normalize_resolved_indices(ref_copy))
                    combined.update(linked_indices)
                    _set_resolved_from_indices(
                        ref_copy,
                        sorted(combined),
                        statement_index=statement["index"],
                        statements=statements,
                    )

                final_indices = _normalize_resolved_indices(ref_copy)
                if final_indices:
                    stats["absolute_references_resolved"] += 1
                else:
                    stats["absolute_references_unresolved"] += 1
                    unresolved.append(
                        {
                            "part_file": statement.get("part_file"),
                            "part_statement_index": statement.get("part_statement_index"),
                            "index": statement.get("index"),
                            "raw": ref_copy.get("raw"),
                            "target": ref_copy.get("target"),
                        }
                    )

                status = _assign_analysis_status(ref_copy)
                stats[f"analysis_{status}_total"] += 1
                analysis_by_kind["absolute"][status] += 1
                updated_references.append(ref_copy)

        statement["references"] = updated_references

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
