"""Consolidate paired BM25 relevance grades and adjudication results."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--artifact-dir", type=Path, required=True)
    prepare.add_argument("--parts", type=int, default=6)
    prepare.add_argument("--queue-output", type=Path, required=True)
    prepare.add_argument("--resolved-output", type=Path, required=True)

    finalize = subparsers.add_parser("finalize")
    finalize.add_argument("--existing", type=Path, required=True)
    finalize.add_argument("--resolved", type=Path, required=True)
    finalize.add_argument("--queue", type=Path, required=True)
    finalize.add_argument("--adjudication-a", type=Path, required=True)
    finalize.add_argument("--adjudication-b", type=Path, required=True)
    finalize.add_argument("--manual", type=Path)
    finalize.add_argument("--unresolved-output", type=Path, required=True)
    finalize.add_argument("--output", type=Path, required=True)
    return parser


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _key(item: dict[str, Any]) -> tuple[str, str]:
    return str(item["case_id"]), str(item["chunk_id"])


def _judgment_map(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for item in _read(path)["judgments"]:
        key = _key(item)
        if key in result:
            raise ValueError(f"Duplicate judgment in {path}: {key}")
        grade = int(item["grade"])
        if grade < 0 or grade > 3:
            raise ValueError(f"Invalid grade in {path}: {key}={grade}")
        result[key] = dict(item, grade=grade)
    return result


def _quadratic_weighted_kappa(pairs: list[tuple[int, int]]) -> float:
    observed = Counter(pairs)
    left = Counter(first for first, _second in pairs)
    right = Counter(second for _first, second in pairs)
    count = len(pairs)
    observed_weight = sum(
        ((first - second) ** 2 / 9) * frequency / count
        for (first, second), frequency in observed.items()
    )
    expected_weight = sum(
        ((first - second) ** 2 / 9) * (left[first] / count) * (right[second] / count)
        for first in range(4)
        for second in range(4)
    )
    return 1.0 if expected_weight == 0 else 1 - observed_weight / expected_weight


def _blind_items(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for case in _read(path)["cases"]:
        for candidate in case["candidates"]:
            item = {
                "case_id": case["case_id"],
                "query": case["query"],
                "reference_answer": case["reference_answer"],
                "chunk_id": candidate["chunk_id"],
                "candidate_text": candidate["text"],
            }
            key = _key(item)
            if key in result:
                raise ValueError(f"Duplicate blind candidate in {path}: {key}")
            result[key] = item
    return result


def prepare(args: argparse.Namespace) -> int:
    paired: list[tuple[int, int]] = []
    resolved: list[dict[str, Any]] = []
    queue: list[dict[str, Any]] = []
    for part in range(1, args.parts + 1):
        blind_path = args.artifact_dir / f"bm25_blind_pool_part_{part}.json"
        items = _blind_items(blind_path)
        first = _judgment_map(args.artifact_dir / f"bm25_judgments_part_{part}a.json")
        second = _judgment_map(args.artifact_dir / f"bm25_judgments_part_{part}b.json")
        if items.keys() != first.keys() or items.keys() != second.keys():
            raise ValueError(f"Coverage mismatch for BM25 grading part {part}")
        for key in sorted(items):
            left = first[key]
            right = second[key]
            grades = int(left["grade"]), int(right["grade"])
            paired.append(grades)
            if (grades[0] >= 2) == (grades[1] >= 2):
                grade = min(grades)
                rationale = left.get("rationale") or right.get("rationale")
                resolved.append(
                    {
                        "case_id": key[0],
                        "chunk_id": key[1],
                        "grade": grade,
                        **({"rationale": rationale} if rationale else {}),
                        "resolution": (
                            "two-grader agreement"
                            if grades[0] == grades[1]
                            else "same-class conservative lower grade"
                        ),
                    }
                )
                continue
            labels = [
                {"grade": grades[0], "rationale": left.get("rationale")},
                {"grade": grades[1], "rationale": right.get("rationale")},
            ]
            digest = hashlib.sha256(f"{key[0]}\0{key[1]}".encode()).digest()
            if digest[0] % 2:
                labels.reverse()
            queue.append({**items[key], "prior_blind_labels": labels})

    count = len(paired)
    agreement = {
        "candidate_count": count,
        "exact_grade_agreement": round(
            sum(left == right for left, right in paired) / count, 4
        ),
        "answer_bearing_threshold_agreement": round(
            sum((left >= 2) == (right >= 2) for left, right in paired) / count,
            4,
        ),
        "quadratic_weighted_cohen_kappa": round(_quadratic_weighted_kappa(paired), 4),
        "initial_threshold_disagreements": len(queue),
        "agent_judges_are_correlated_not_independent_humans": True,
    }
    _write(
        args.resolved_output,
        {"schema_version": 1, "agreement": agreement, "judgments": resolved},
    )
    _write(
        args.queue_output,
        {
            "schema_version": 1,
            "instructions": (
                "Assign a final 0-3 relevance grade from the query, reference answer, "
                "and candidate evidence. Prior labels are anonymized and deterministically "
                "ordered."
            ),
            "agreement": agreement,
            "items": queue,
        },
    )
    print(json.dumps(agreement))
    return 0


def finalize(args: argparse.Namespace) -> int:
    existing_payload = _read(args.existing)
    resolved_payload = _read(args.resolved)
    queue_payload = _read(args.queue)
    queue = {_key(item): item for item in queue_payload["items"]}
    first = _judgment_map(args.adjudication_a)
    second = _judgment_map(args.adjudication_b)
    if first.keys() != queue.keys() or second.keys() != queue.keys():
        raise ValueError("Adjudication coverage does not match the queue")
    manual = _judgment_map(args.manual) if args.manual else {}

    adjudicated: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    remaining_after_two_adjudicators = 0
    for key in sorted(queue):
        left = first[key]
        right = second[key]
        grades = int(left["grade"]), int(right["grade"])
        if (grades[0] >= 2) == (grades[1] >= 2):
            grade = min(grades)
            rationale = left.get("rationale") or right.get("rationale")
            resolution = "two-adjudicator resolution"
        elif key in manual:
            remaining_after_two_adjudicators += 1
            grade = int(manual[key]["grade"])
            rationale = manual[key].get("rationale")
            resolution = "manual evidence review"
        else:
            remaining_after_two_adjudicators += 1
            unresolved.append(
                {
                    **queue[key],
                    "adjudicator_labels": [left, right],
                }
            )
            continue
        adjudicated.append(
            {
                "case_id": key[0],
                "chunk_id": key[1],
                "grade": grade,
                **({"rationale": rationale} if rationale else {}),
                "resolution": resolution,
            }
        )

    _write(
        args.unresolved_output,
        {"schema_version": 1, "items": unresolved},
    )
    if unresolved:
        raise ValueError(
            f"{len(unresolved)} threshold disputes still require --manual judgments"
        )

    all_judgments = [
        *existing_payload["judgments"],
        *resolved_payload["judgments"],
        *adjudicated,
    ]
    keys = [_key(item) for item in all_judgments]
    if len(keys) != len(set(keys)):
        raise ValueError("Existing and BM25 judgments overlap")
    agreement = {
        "prior_pool": existing_payload.get("agreement"),
        "bm25_candidate_delta": {
            **resolved_payload["agreement"],
            "remaining_after_two_adjudicators": remaining_after_two_adjudicators,
            "remaining_after_manual_review": len(unresolved),
        },
        "candidate_count": len(all_judgments),
        "agent_judges_are_correlated_not_independent_humans": True,
    }
    _write(
        args.output,
        {
            "schema_version": 1,
            "description": (
                "Consolidated blinded relevance judgments for the original and "
                "pg_textsearch candidate pools."
            ),
            "agreement": agreement,
            "judgments": sorted(all_judgments, key=_key),
        },
    )
    return 0


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "prepare":
        return prepare(args)
    if args.command == "finalize":
        return finalize(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
