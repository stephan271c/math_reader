#!/usr/bin/env python3
"""Build and score a two-task equation-resolution review queue."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from doc_processing.references.equation_link import equation_link_from_payload

REVIEW_TASKS = ("semantic_owner", "geometry")
SEVERE_ERROR_LABELS = (
    "wrong_owner",
    "source_mention_selected",
    "future_equation_selected",
)

QUEUE_FIELDS = (
    "case_id",
    "task",
    "paper_id",
    "source_statement_index",
    "reference_index",
    "raw_reference",
    "canonical_labels",
    "predicted_parse",
    "predicted_semantic_status",
    "predicted_owner_statement_index",
    "predicted_owner_candidates",
    "predicted_semantic_method",
    "predicted_geometry_exactness",
    "predicted_geometry_status",
    "predicted_geometry_method",
    "predicted_bbox_refs",
    "predicted_owner_regions",
    "label_shape",
    "owner_relation",
    "proof_ownership",
    "marker_state",
    "repeated_label",
    "split_formula_blocks",
    "page_distance",
    "tex_available",
    "gold_is_equation",
    "gold_owner_statement_index",
    "gold_owner_in_candidates",
    "gold_exact_bbox_correct",
    "gold_geometry_acceptable",
    "severe_error",
    "reviewer",
    "notes",
)

_CANDIDATE_LOCATOR_RE = re.compile(
    r"\(\s*([A-Za-z]?\d+(?:\.\d+)*)\s*\)|\\tag\*?\{\s*([^}]+)\s*\}",
    re.IGNORECASE,
)


def _case_id(
    paper_id: str,
    source_index: int,
    reference_index: int,
    task: str,
) -> str:
    raw = f"equation|{paper_id}|{source_index}|{reference_index}|{task}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _strict_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _csv_int(value: object) -> int | None:
    direct = _strict_int(value)
    if direct is not None:
        return direct
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _page_indices(regions: Sequence[Mapping[str, Any]]) -> set[int]:
    return {
        page
        for region in regions
        if (page := _strict_int(region.get("page_index"))) is not None
    }


def _label_shape(labels: Sequence[str]) -> str:
    if labels and all(label.isdigit() for label in labels):
        return "simple"
    if labels and all("." in label for label in labels):
        return "dotted"
    return "other"


def _owner_relation(source_index: int, owner_index: int | None) -> str:
    if owner_index is None:
        return "ownerless"
    if owner_index == source_index:
        return "same_statement"
    return "previous_statement" if owner_index < source_index else "future_statement"


def _json_cell(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def build_equation_review_queue(
    statements: Sequence[Mapping[str, Any]],
    *,
    paper_id: str,
) -> list[dict[str, Any]]:
    """Emit two independently labelable rows for every equation mention."""

    rows: list[dict[str, Any]] = []
    for source_position, statement in enumerate(statements):
        source_index = _strict_int(statement.get("index"))
        if source_index is None:
            source_index = source_position
        references = statement.get("references")
        if not isinstance(references, list):
            continue
        source_regions: list[Mapping[str, Any]] = []
        for field_name in ("pdf_regions", "proof_pdf_regions"):
            raw_regions = statement.get(field_name)
            if isinstance(raw_regions, list):
                source_regions.extend(
                    region for region in raw_regions if isinstance(region, Mapping)
                )
        source_pages = _page_indices(source_regions)

        for reference_index, reference in enumerate(references):
            if not isinstance(reference, Mapping):
                continue
            link = equation_link_from_payload(reference.get("equation_link"))
            raw_reference = str(reference.get("raw") or "")
            candidate_labels = [
                first or second
                for first, second in _CANDIDATE_LOCATOR_RE.findall(raw_reference)
                if first or second
            ]
            predicted_parse = (
                link is not None or reference.get("equation_reference") is True
            )
            if not predicted_parse and not candidate_labels:
                continue
            semantic = link.semantic_resolution if link is not None else None
            geometry = link.geometry_resolution if link is not None else None
            labels = link.equation_labels if link is not None else candidate_labels
            owner_index = (
                semantic.owner_statement_index if semantic is not None else None
            )
            owner_candidates = (
                [
                    owner_index,
                    *(
                        _strict_int(item.get("owner_statement_index"))
                        for item in semantic.alternatives
                    ),
                ]
                if semantic is not None
                else []
            )
            owner_candidates = [item for item in owner_candidates if item is not None]
            geometry_regions: list[Mapping[str, Any]] = [
                *(geometry.bbox_refs if geometry is not None else []),
                *(geometry.owner_regions if geometry is not None else []),
            ]
            target_pages = _page_indices(geometry_regions)
            page_distance = (
                min(
                    abs(target - source)
                    for target in target_pages
                    for source in source_pages
                )
                if target_pages and source_pages
                else None
            )
            proof_ownership = any(
                str(region.get("region_role") or "").startswith("proof_")
                for region in (geometry.owner_regions if geometry is not None else [])
            )
            bbox_fragment_count = len(geometry.bbox_refs) if geometry is not None else 0
            common = {
                "paper_id": paper_id,
                "source_statement_index": source_index,
                "reference_index": reference_index,
                "raw_reference": raw_reference,
                "canonical_labels": _json_cell(labels),
                "predicted_parse": predicted_parse,
                "predicted_semantic_status": (
                    semantic.status if semantic is not None else "not_parsed"
                ),
                "predicted_owner_statement_index": owner_index,
                "predicted_owner_candidates": _json_cell(owner_candidates),
                "predicted_semantic_method": (
                    semantic.method if semantic is not None else ""
                ),
                "predicted_geometry_exactness": (
                    geometry.exactness if geometry is not None else "none"
                ),
                "predicted_geometry_status": (
                    geometry.status if geometry is not None else "not_parsed"
                ),
                "predicted_geometry_method": (
                    geometry.method if geometry is not None else "not_parsed"
                ),
                "predicted_bbox_refs": _json_cell(
                    geometry.bbox_refs if geometry is not None else []
                ),
                "predicted_owner_regions": _json_cell(
                    geometry.owner_regions if geometry is not None else []
                ),
                "label_shape": _label_shape(labels),
                "owner_relation": _owner_relation(source_index, owner_index),
                "proof_ownership": proof_ownership,
                "marker_state": (
                    "omitted"
                    if geometry is not None and geometry.marker_omitted
                    else "present"
                    if geometry is not None and geometry.bbox_refs
                    else "unlocated"
                ),
                "repeated_label": bool(semantic and semantic.alternatives)
                or bool(geometry and geometry.label_occurrence_count > 1),
                "split_formula_blocks": bbox_fragment_count > 1,
                "page_distance": page_distance,
                "tex_available": bool(
                    semantic and semantic.target_identity is not None
                ),
                "gold_is_equation": "",
                "gold_owner_statement_index": "",
                "gold_owner_in_candidates": "",
                "gold_exact_bbox_correct": "",
                "gold_geometry_acceptable": "",
                "severe_error": "",
                "reviewer": "",
                "notes": "",
            }
            for task in REVIEW_TASKS:
                rows.append(
                    {
                        "case_id": _case_id(
                            paper_id, source_index, reference_index, task
                        ),
                        "task": task,
                        **common,
                    }
                )
    return rows


def _bool_label(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    return None


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def _owner_candidate_indices(value: object) -> set[int]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return set()
    if not isinstance(value, list):
        return set()
    return {index for item in value if (index := _strict_int(item)) is not None}


def evaluate_equation_review_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score reviewed semantic and geometry rows without merging their tasks."""

    semantic_rows = [row for row in rows if row.get("task") == "semantic_owner"]
    geometry_rows = [row for row in rows if row.get("task") == "geometry"]

    parse_labeled = [
        row
        for row in semantic_rows
        if _bool_label(row.get("gold_is_equation")) is not None
    ]
    true_positives = sum(
        _bool_label(row.get("gold_is_equation")) is True
        and _bool_label(row.get("predicted_parse")) is True
        for row in parse_labeled
    )
    false_positives = sum(
        _bool_label(row.get("gold_is_equation")) is False
        and _bool_label(row.get("predicted_parse")) is True
        for row in parse_labeled
    )
    false_negatives = sum(
        _bool_label(row.get("gold_is_equation")) is True
        and _bool_label(row.get("predicted_parse")) is False
        for row in parse_labeled
    )
    owner_labeled = [
        row
        for row in semantic_rows
        if _csv_int(row.get("gold_owner_statement_index")) is not None
    ]
    owner_correct = sum(
        _csv_int(row.get("gold_owner_statement_index"))
        == _csv_int(row.get("predicted_owner_statement_index"))
        for row in owner_labeled
    )
    candidate_correct = sum(
        _csv_int(row.get("gold_owner_statement_index"))
        in _owner_candidate_indices(row.get("predicted_owner_candidates"))
        for row in owner_labeled
    )

    exact_labeled = [
        row
        for row in geometry_rows
        if _bool_label(row.get("gold_exact_bbox_correct")) is not None
    ]
    acceptable_labeled = [
        row
        for row in geometry_rows
        if _bool_label(row.get("gold_geometry_acceptable")) is not None
    ]
    severe_counts = Counter(
        str(row.get("severe_error"))
        for row in rows
        if row.get("severe_error") in SEVERE_ERROR_LABELS
    )
    semantic_status_counts = Counter(
        str(row.get("predicted_semantic_status")) for row in semantic_rows
    )
    geometry_status_counts = Counter(
        str(row.get("predicted_geometry_status")) for row in geometry_rows
    )
    return {
        "parse": {
            "precision": _rate(true_positives, true_positives + false_positives),
            "recall": _rate(true_positives, true_positives + false_negatives),
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "labeled": len(parse_labeled),
        },
        "semantic_owner": {
            "top1_accuracy": _rate(owner_correct, len(owner_labeled)),
            "candidate_recall": _rate(candidate_correct, len(owner_labeled)),
            "labeled": len(owner_labeled),
        },
        "geometry": {
            "exact_bbox_accuracy": _rate(
                sum(
                    _bool_label(row.get("gold_exact_bbox_correct")) is True
                    for row in exact_labeled
                ),
                len(exact_labeled),
            ),
            "acceptable_region_coverage": _rate(
                sum(
                    _bool_label(row.get("gold_geometry_acceptable")) is True
                    for row in acceptable_labeled
                ),
                len(acceptable_labeled),
            ),
            "exact_labeled": len(exact_labeled),
            "acceptable_labeled": len(acceptable_labeled),
        },
        "predicted_status_counts": {
            "semantic": dict(sorted(semantic_status_counts.items())),
            "geometry": dict(sorted(geometry_status_counts.items())),
        },
        "severe_errors": {label: severe_counts[label] for label in SEVERE_ERROR_LABELS},
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer: csv.DictWriter[str] = csv.DictWriter(
            handle,
            fieldnames=QUEUE_FIELDS,
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="resolved statements JSON")
    parser.add_argument("output", type=Path, help="review queue CSV")
    parser.add_argument("--paper-id", default=None)
    parser.add_argument("--metrics", type=Path, default=None)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    statements = payload.get("statements") if isinstance(payload, Mapping) else None
    if not isinstance(statements, list):
        raise ValueError("input must contain a statements list")
    paper_id = args.paper_id or str(payload.get("document_id") or args.input.stem)
    rows = build_equation_review_queue(statements, paper_id=paper_id)
    _write_csv(args.output, rows)
    if args.metrics is not None:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(
            json.dumps(evaluate_equation_review_rows(rows), indent=2, sort_keys=True),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
