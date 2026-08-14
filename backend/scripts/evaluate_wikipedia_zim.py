"""Run the bounded, offline judged-query gate for a mathematics Wikipedia ZIM."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from app.references.wikipedia import LibzimWikipediaBackend, WikipediaZimAdapter


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = REPOSITORY_ROOT / ".runtime/references/wikipedia-mathematics.zim"
DEFAULT_CASES = REPOSITORY_ROOT / "docs/reference-search/wikipedia-zim-evaluation.json"


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    case_id: str
    query: str
    expected_title: str
    observed_rank: int | None
    max_accepted_rank: int
    elapsed_ms: float
    titles: tuple[str, ...]
    formula_readable: bool | None
    passed: bool


def evaluate(
    adapter: WikipediaZimAdapter, cases: list[dict[str, Any]]
) -> list[EvaluationResult]:
    """Evaluate fixed local cases without network access or unbounded reads."""

    evaluated: list[EvaluationResult] = []
    for case in cases:
        limit = int(case.get("limit", 5))
        started = perf_counter()
        results = adapter.search(str(case["query"]), limit=limit)
        elapsed_ms = (perf_counter() - started) * 1_000
        expected = str(case["expected_title"])
        rank = next(
            (
                index
                for index, result in enumerate(results, start=1)
                if result.title.casefold() == expected.casefold()
            ),
            None,
        )
        formula_readable: bool | None = None
        if case.get("require_formula") and rank is not None:
            fetched = adapter.fetch(results[rank - 1].article_id, max_chars=12_000)
            formula_readable = "$" in fetched.content or "<math" in fetched.content
        max_rank = int(case["max_accepted_rank"])
        passed = rank is not None and rank <= max_rank and formula_readable is not False
        evaluated.append(
            EvaluationResult(
                case_id=str(case["case_id"]),
                query=str(case["query"]),
                expected_title=expected,
                observed_rank=rank,
                max_accepted_rank=max_rank,
                elapsed_ms=round(elapsed_ms, 3),
                titles=tuple(result.title for result in results),
                formula_readable=formula_readable,
                passed=passed,
            )
        )
    return evaluated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    payload = json.loads(args.cases.read_text(encoding="utf-8"))
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(
            "Wikipedia evaluation fixture requires a non-empty cases list."
        )
    adapter = WikipediaZimAdapter(
        LibzimWikipediaBackend(args.archive),
        handle_secret=b"offline-evaluation-handle-secret",
    )
    results = evaluate(adapter, cases)
    report = {
        "archive": str(args.archive.resolve()),
        "all_passed": all(result.passed for result in results),
        "results": [asdict(result) for result in results],
    }
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
