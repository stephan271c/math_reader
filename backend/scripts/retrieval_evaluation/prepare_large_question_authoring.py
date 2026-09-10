"""Prepare and merge blinded question-authoring shards for the large eval."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any


QUESTION_TYPES = ("natural", "stemming", "notation")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--papers", type=Path, required=True)
    prepare.add_argument("--chunks", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--parts", type=int, default=12)

    merge = subparsers.add_parser("merge")
    merge.add_argument("--pilot-cases", type=Path, required=True)
    merge.add_argument("--papers", type=Path, required=True)
    merge.add_argument("--chunks", type=Path, required=True)
    merge.add_argument("--drafts", type=Path, nargs="+", required=True)
    merge.add_argument("--output", type=Path, required=True)
    return parser


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(args: argparse.Namespace) -> int:
    papers = _read(args.papers)["papers"]
    chunks = {
        paper["paper_id"]: paper["chunks"] for paper in _read(args.chunks)["papers"]
    }
    new_papers = [
        paper for paper in papers if paper["sample_origin"] == "deterministic_extension"
    ]
    if len(new_papers) % args.parts:
        raise ValueError("New paper count must divide evenly across parts")
    shards: list[list[dict[str, Any]]] = [[] for _ in range(args.parts)]
    # Round-robin over the corpus ordering spreads quarters and lengths across authors.
    for index, paper in enumerate(new_papers):
        shards[index % args.parts].append(
            {**paper, "chunks": chunks[paper["paper_id"]]}
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, shard in enumerate(shards, start=1):
        payload = {
            "schema_version": 1,
            "instructions": {
                "task": (
                    "Write exactly three answerable retrieval questions per paper "
                    "without seeing retrieval output."
                ),
                "question_types": {
                    "natural": "Natural-language question about a substantive result.",
                    "stemming": (
                        "Natural question deliberately using a useful morphological "
                        "variant or synonym of terminology in the answer evidence."
                    ),
                    "notation": (
                        "Question using a meaningful LaTeX/Unicode/ASCII notation "
                        "variant while remaining understandable."
                    ),
                },
                "requirements": [
                    "Each question must be answerable from one or more supplied chunks.",
                    "Do not name the paper, title, authors, or chunk identifiers in the query.",
                    "Provide a concise reference answer and evidence rationale.",
                    "authored_relevance maps local chunk_id values to grades 0-3; include every clearly answer-bearing supplied chunk you identify and assign at least one grade 2 or 3.",
                    "Use stable unique ids beginning with the paper_id.",
                ],
                "output_schema": {
                    "schema_version": 1,
                    "author": "large_author_N",
                    "cases": [
                        {
                            "id": "paper-id-descriptive-slug",
                            "paper_id": "paper-id",
                            "query": "question",
                            "query_type": "natural|stemming|notation",
                            "answer": "reference answer",
                            "rationale": "why the cited chunks answer it",
                            "authored_relevance": {"chunk_0001": 3},
                        }
                    ],
                },
            },
            "papers": shard,
        }
        path = args.output_dir / f"large_question_authoring_part_{index}.json"
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"parts": args.parts, "papers": len(new_papers)}))
    return 0


def merge(args: argparse.Namespace) -> int:
    paper_payload = _read(args.papers)
    new_ids = {
        paper["paper_id"]
        for paper in paper_payload["papers"]
        if paper["sample_origin"] == "deterministic_extension"
    }
    available = {
        (paper["paper_id"], chunk["chunk_id"])
        for paper in _read(args.chunks)["papers"]
        for chunk in paper["chunks"]
    }
    cases: list[dict[str, Any]] = []
    for path in args.drafts:
        payload = _read(path)
        for raw_case in payload["cases"]:
            case = dict(raw_case)
            # Accept the common authoring aliases while emitting one canonical
            # schema for the evaluator.
            case.setdefault("id", case.get("query_id"))
            case.setdefault("query", case.get("question"))
            cases.append(case)
    authored_case_ids: set[str] = set()
    query_counts: Counter[tuple[str, str]] = Counter()
    paper_counts: Counter[str] = Counter()
    for case in cases:
        if not case.get("id") or not case.get("query") or not case.get("answer"):
            raise ValueError(f"Incomplete authored case: {case!r}")
        case_id = str(case["id"])
        paper_id = str(case["paper_id"])
        query_type = str(case["query_type"])
        if case_id in authored_case_ids:
            raise ValueError(f"Duplicate case id: {case_id}")
        authored_case_ids.add(case_id)
        if paper_id not in new_ids:
            raise ValueError(f"Unexpected authored paper: {paper_id}")
        if query_type not in QUESTION_TYPES:
            raise ValueError(f"Invalid query type for {case_id}: {query_type}")
        if not str(case["query"]).strip() or not str(case["answer"]).strip():
            raise ValueError(f"Empty query or answer: {case_id}")
        grades = {
            str(key): int(value) for key, value in case["authored_relevance"].items()
        }
        missing = {(paper_id, chunk_id) for chunk_id in grades} - available
        if missing:
            raise ValueError(f"Missing chunks for {case_id}: {sorted(missing)}")
        if not any(grade >= 2 for grade in grades.values()):
            raise ValueError(f"No answer-bearing chunk for {case_id}")
        if any(grade < 0 or grade > 3 for grade in grades.values()):
            raise ValueError(f"Invalid relevance grade for {case_id}")
        case["authored_relevance"] = grades
        query_counts[(paper_id, query_type)] += 1
        paper_counts[paper_id] += 1
    expected_types = {
        (paper_id, query_type) for paper_id in new_ids for query_type in QUESTION_TYPES
    }
    if set(query_counts) != expected_types or any(
        count != 1 for count in query_counts.values()
    ):
        raise ValueError("Every new paper must have exactly one question of each type")
    if any(count != 3 for count in paper_counts.values()):
        raise ValueError("Every new paper must have exactly three questions")

    pilot = _read(args.pilot_cases)
    pilot_cases = pilot["cases"]
    pilot_case_ids = {case["id"] for case in pilot_cases}
    if pilot_case_ids & authored_case_ids:
        raise ValueError("New and pilot case ids overlap")
    output = {
        "schema_version": 1,
        "description": (
            "108 source-authored retrieval questions over 36 papers: the original "
            "36 pilot questions plus 72 blinded questions for 24 new papers."
        ),
        "question_design": {
            "questions_per_paper": 3,
            "types": list(QUESTION_TYPES),
            "retrieval_output_visible_during_authoring": False,
        },
        "cases": [*pilot_cases, *sorted(cases, key=lambda case: case["id"])],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "pilot_cases": len(pilot_cases),
                "new_cases": len(cases),
                "total": len(output["cases"]),
            }
        )
    )
    return 0


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "prepare":
        return prepare(args)
    if args.command == "merge":
        return merge(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
