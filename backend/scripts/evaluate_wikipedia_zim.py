"""Run the bounded, offline judged-query gate for a mathematics Wikipedia ZIM."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from app.external_sources.wikipedia import (
    LibzimWikipediaBackend,
    WikipediaZimAdapter,
    wikipedia_math_is_complete,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = (
    REPOSITORY_ROOT / ".runtime/external_sources/wikipedia-mathematics.zim"
)
DEFAULT_CASES = (
    REPOSITORY_ROOT / "docs/external-source-search/wikipedia-zim-evaluation.json"
)
_MAX_FETCH_WINDOWS = 1_000


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    case_id: str
    query: str
    expected_title: str
    observed_rank: int | None
    max_accepted_rank: int
    elapsed_ms: float
    titles: tuple[str, ...]
    substantive_text_present: bool | None
    formula_readable: bool | None
    fetch_window_count: int | None
    windows_complete: bool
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
        expected_text = case.get("expected_text")
        substantive_text_present: bool | None = None
        if expected_text is not None and rank is not None:
            substantive_text_present = (
                str(expected_text).casefold() in results[rank - 1].chunk.casefold()
            )
        formula_readable: bool | None = None
        fetch_window_count: int | None = None
        windows_complete = all(
            wikipedia_math_is_complete(result.chunk) for result in results
        )
        if case.get("require_formula") and rank is not None:
            article_id = results[rank - 1].article_id
            fetch_max_chars = int(case.get("fetch_max_chars", 12_000))
            fetched_windows: list[str] = []
            seen_cursors: set[str] = set()
            cursor: str | None = None
            for _ in range(_MAX_FETCH_WINDOWS):
                fetched = adapter.fetch(
                    article_id,
                    cursor=cursor,
                    max_chars=fetch_max_chars,
                )
                fetched_windows.append(fetched.content)
                windows_complete = (
                    windows_complete
                    and bool(fetched.content)
                    and wikipedia_math_is_complete(fetched.content)
                )
                cursor = fetched.next_cursor
                if cursor is None:
                    break
                if cursor in seen_cursors:
                    raise ValueError("Wikipedia evaluation cursor did not advance.")
                seen_cursors.add(cursor)
            else:
                raise ValueError("Wikipedia evaluation exceeded its fetch window cap.")
            fetched_content = "".join(fetched_windows)
            fetch_window_count = len(fetched_windows)
            expected_formula = case.get("expected_formula")
            formula_readable = (
                str(expected_formula) in fetched_content
                if expected_formula is not None
                else ("$" in fetched_content or "<math" in fetched_content.casefold())
            )
        max_rank = int(case["max_accepted_rank"])
        passed = (
            rank is not None
            and rank <= max_rank
            and substantive_text_present is not False
            and formula_readable is not False
            and windows_complete
        )
        evaluated.append(
            EvaluationResult(
                case_id=str(case["case_id"]),
                query=str(case["query"]),
                expected_title=expected,
                observed_rank=rank,
                max_accepted_rank=max_rank,
                elapsed_ms=round(elapsed_ms, 3),
                titles=tuple(result.title for result in results),
                substantive_text_present=substantive_text_present,
                formula_readable=formula_readable,
                fetch_window_count=fetch_window_count,
                windows_complete=windows_complete,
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
    adapter = WikipediaZimAdapter(LibzimWikipediaBackend(args.archive))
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
