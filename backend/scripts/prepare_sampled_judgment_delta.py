"""Build blinded grading shards for candidates not covered by prior judgments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


GRADING_SCALE = {
    "3": "directly and sufficiently answers",
    "2": "substantial answer evidence but incomplete",
    "1": "related/contextual, not answer-bearing",
    "0": "irrelevant",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--known-judgments", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parts", type=int, default=6)
    parser.add_argument("--prefix", default="bm25_blind_pool_part")
    return parser


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(args: argparse.Namespace) -> int:
    if args.parts <= 0:
        raise ValueError("parts must be positive")
    cases = {case["id"]: case for case in _read(args.cases)["cases"]}
    known = {
        (item["case_id"], item["chunk_id"])
        for item in _read(args.known_judgments)["judgments"]
    }
    for case in cases.values():
        for chunk_id in case["authored_relevance"]:
            global_id = (
                chunk_id if ":" in chunk_id else f"{case['paper_id']}:{chunk_id}"
            )
            known.add((case["id"], global_id))

    candidates_by_case: dict[str, dict[str, dict[str, Any]]] = {}
    for item in _read(args.pool)["items"]:
        key = (item["case_id"], item["chunk_id"])
        if key in known:
            continue
        candidates_by_case.setdefault(item["case_id"], {}).setdefault(
            item["chunk_id"],
            {
                "chunk_id": item["chunk_id"],
                "paper_id": item["paper_id"],
                "text": item["text"],
            },
        )

    shards: list[list[dict[str, Any]]] = [[] for _ in range(args.parts)]
    shard_sizes = [0] * args.parts
    ordered = sorted(
        candidates_by_case.items(),
        key=lambda item: (-len(item[1]), item[0]),
    )
    for case_id, candidate_map in ordered:
        shard_index = min(range(args.parts), key=lambda index: shard_sizes[index])
        case = cases[case_id]
        candidates = [candidate_map[key] for key in sorted(candidate_map)]
        shards[shard_index].append(
            {
                "case_id": case_id,
                "query": case["query"],
                "reference_answer": case["answer"],
                "candidates": candidates,
            }
        )
        shard_sizes[shard_index] += len(candidates)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, shard in enumerate(shards, start=1):
        payload = {
            "schema_version": 1,
            "description": (
                "Blinded pg_textsearch candidate delta; retrieval system identity "
                "is omitted. Grade every candidate independently from 0 to 3."
            ),
            "grading_scale": GRADING_SCALE,
            "cases": shard,
        }
        path = args.output_dir / f"{args.prefix}_{index}.json"
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "new_candidates": sum(shard_sizes),
                "shard_sizes": shard_sizes,
                "case_count": len(candidates_by_case),
            }
        )
    )
    return 0


def main() -> int:
    return prepare(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
