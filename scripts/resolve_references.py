#!/usr/bin/env python3
"""
Resolve statement references across GLM-5 part JSON files.

This script loads one paper's ``*_part_*.json`` files from an ``llm_output/GLM-5``
directory, flattens statement entries into a single global index, and enriches:
1. absolute references with resolved local target indexes when typed matches exist
2. citation-style semantic references with parsed cited statement type/number
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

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
EQUATION_PAREN_SEGMENT_RE = re.compile(r"\(\s*([A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)\s*\)")
EQUATION_STYLE_RE = re.compile(
    r"^\s*(?:Eq(?:uation)?\.?\s*)?"
    r"\(\s*[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*\s*\)"
    r"(?:\s*(?:,|and|-)\s*\(\s*[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*\s*\))*\s*$",
    re.IGNORECASE,
)
ASSUMPTION_BLOCK_RE = re.compile(r"^\s*assumptions?\b(?P<body>.*)$", re.IGNORECASE)
ASSUMPTION_RANGE_RE = re.compile(r"(?P<start>\d+)\s*-\s*(?P<end>\d+)")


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


def parse_absolute_reference(raw_text: Any) -> tuple[str | None, str | None]:
    if not isinstance(raw_text, str):
        return None, None
    match = ABSOLUTE_REFERENCE_RE.search(raw_text)
    if not match:
        return None, None
    parsed_type = normalize_type(match.group("type"))
    parsed_label = normalize_label(match.group("label"))
    return parsed_type, parsed_label


def has_non_empty_citation(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def extract_citation_token(raw_text: Any, citation: Any) -> str | None:
    if isinstance(citation, str) and citation.strip():
        return citation.strip()
    if not isinstance(raw_text, str):
        return None
    match = re.match(r"^\s*(\[[^\]]+\])", raw_text)
    if not match:
        return None
    return match.group(1).strip()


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
    if not EQUATION_STYLE_RE.match(raw_text):
        return []
    labels: list[str] = []
    seen: set[str] = set()
    for segment in EQUATION_PAREN_SEGMENT_RE.findall(raw_text):
        normalized = normalize_label(segment)
        if normalized and normalized not in seen:
            seen.add(normalized)
            labels.append(normalized)
    return labels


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

    # Guard false positives such as "Bochner's theorem [28]" where [28] is
    # a citation index and not theorem numbering.
    type_before_bracket_pattern = re.compile(
        rf"\b(?:{ABSOLUTE_TYPE_GROUP})\b\.?\s*\[\s*{re.escape(parsed_label)}(?:\s*,\s*\d+)*\s*\]",
        re.IGNORECASE,
    )
    return bool(type_before_bracket_pattern.search(raw_text))


def enrich_reference_classification(ref_copy: dict[str, Any]) -> None:
    raw_text = ref_copy.get("raw")
    equation_labels = parse_equation_labels(raw_text)
    if equation_labels:
        ref_copy["equation_reference"] = True
        ref_copy["equation_labels"] = equation_labels

    pure_citation_parts = parse_pure_citation(raw_text)
    if pure_citation_parts:
        ref_copy["citation_reference"] = True
        ref_copy["citation_items"] = pure_citation_parts

    citation_token = extract_citation_token(raw_text, ref_copy.get("citation"))
    if citation_token:
        cited_type, cited_number = parse_absolute_reference(raw_text)
        if (
            cited_type
            and cited_number
            and not should_skip_semantic_citation_parse(raw_text, citation_token, cited_number)
        ):
            ref_copy["citation_statement_type"] = cited_type
            ref_copy["citation_statement_number"] = cited_number


def discover_part_files(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.glob(PART_PATTERN) if path.is_file())


def load_flattened_statements(part_files: list[Path]) -> tuple[list[dict[str, Any]], int, int]:
    statements: list[dict[str, Any]] = []
    processed = 0
    skipped = 0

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

    return statements, processed, skipped


def build_statement_registry(
    statements: list[dict[str, Any]],
) -> dict[tuple[str, str], list[int]]:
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


def choose_nearest_candidate(source_index: int, candidates: list[int]) -> int | None:
    if not candidates:
        return None
    return min(candidates, key=lambda candidate: (abs(candidate - source_index), candidate))


def resolve_references(
    statements: list[dict[str, Any]],
    registry: dict[tuple[str, str], list[int]],
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    stats = {
        "references_total": 0,
        "absolute_references_total": 0,
        "absolute_references_resolved": 0,
        "absolute_references_unresolved": 0,
    }
    unresolved: list[dict[str, Any]] = []

    for statement in statements:
        references = statement.get("references")
        if not isinstance(references, list):
            continue

        updated_references: list[Any] = []
        for ref in references:
            stats["references_total"] += 1

            if not isinstance(ref, dict):
                updated_references.append(ref)
                continue

            ref_copy = dict(ref)
            enrich_reference_classification(ref_copy)

            if ref.get("kind") != "absolute":
                updated_references.append(ref_copy)
                continue

            stats["absolute_references_total"] += 1

            parsed_type, parsed_label_from_raw = parse_absolute_reference(ref_copy.get("raw"))
            target_label = normalize_label(ref_copy.get("target"))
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

            resolved_index: int | None = resolved_indices[0] if resolved_indices else None
            resolved_type: str | None = None
            if resolved_index is not None:
                resolved_type_value = statements[resolved_index].get("type")
                if isinstance(resolved_type_value, str):
                    resolved_type = resolved_type_value

            ref_copy["resolved_index"] = resolved_index
            ref_copy["resolved_type"] = resolved_type
            if len(resolved_indices) > 1:
                ref_copy["resolved_indices"] = resolved_indices

            if not resolved_indices:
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
            else:
                stats["absolute_references_resolved"] += 1

            updated_references.append(ref_copy)

        statement["references"] = updated_references

    return stats, unresolved


def resolve_directory(input_dir: Path, print_unresolved: bool = False) -> dict[str, Any]:
    part_files = discover_part_files(input_dir)
    if not part_files:
        raise FileNotFoundError(f"No part files matching {PART_PATTERN!r} found in {input_dir}")

    statements, parts_processed, parts_skipped = load_flattened_statements(part_files)
    registry = build_statement_registry(statements)
    stats, unresolved = resolve_references(statements, registry)

    absolute_total = stats["absolute_references_total"]
    resolution_rate = (
        round(stats["absolute_references_resolved"] / absolute_total, 6) if absolute_total else 0.0
    )

    summary = {
        "input_dir": str(input_dir),
        "parts_processed": parts_processed,
        "parts_skipped": parts_skipped,
        "statements_total": len(statements),
        "references_total": stats["references_total"],
        "absolute_references_total": stats["absolute_references_total"],
        "absolute_references_resolved": stats["absolute_references_resolved"],
        "absolute_references_unresolved": stats["absolute_references_unresolved"],
        "resolution_rate": resolution_rate,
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
        description="Resolve absolute references across GLM-5 part JSON files for one paper."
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
        result = resolve_directory(input_dir, print_unresolved=args.print_unresolved)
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
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
