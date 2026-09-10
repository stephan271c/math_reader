"""Bounded fuzzy generation benchmark.

Run from backend with ``uv run python -m
scripts.benchmarks.alignment_performance.fuzzy_candidates``.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import types
import statistics
import time
import tracemalloc
from unittest.mock import patch

from doc_processing.layout.alignment import line_span_candidates as candidates
from doc_processing.layout.alignment.line_candidate_selection import (
    select_monotonic_line_candidates,
)
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLine,
    normalize_geometry_match_text,
)
from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.layout_region_types import CandidateLine
from doc_processing.matching import scoring
from doc_processing.matching.tokens import TokenizedText


def fixtures():
    for size in (120, 360):
        tokens = [f"word{index:04d}" for index in range(size)]
        yield f"exact-{size}", " ".join(tokens), [" ".join(tokens[30:42])]
    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    yield (
        "multiline-exact",
        text,
        ["alpha beta gamma delta", "epsilon zeta eta theta", "iota kappa lambda mu"],
    )
    yield (
        "multiline-noisy",
        text,
        ["alpha beta gamna delta", "epsilon zeta extra theta", "iota kappa lambca mu"],
    )
    yield (
        "repetitive",
        " ".join(["alpha beta gamma delta"] * 12),
        ["alpha beta gamma delta"] * 3,
    )
    yield "compact", text, ["alphabetagammadelta", "epsilonzetaetatheta"]
    yield (
        "duplicate-headings",
        "heading alpha beta heading gamma delta",
        ["heading", "alpha beta", "heading", "gamma delta"],
    )
    yield "order-conflict", "alpha beta gamma delta", ["alpha beta gamma delta"] * 2
    yield (
        "truncated",
        text,
        ["alpha beta gamma delta extra", "extra epsilon zeta eta theta"],
    )
    yield "unmatched-run", text, ["alpha beta", "unmatched unicorn", "epsilon zeta"]
    yield (
        "repetitive-noisy",
        " ".join(["alpha beta gamma delta"] * 12),
        ["alpha beta typo delta"] * 3,
    )


def make_inputs(markdown, texts):
    window = TokenizedText.from_text(
        markdown, normalize_geometry_match_text
    ).full_window
    lines = [
        CandidateLine(
            line=PdfLine(
                page_index=0,
                block_index=0,
                line_index=index,
                global_line_index=index,
                bbox_2d=PdfRect.from_bbox([0, index * 20, 100, index * 20 + 20]),
                text=text,
                norm=normalize_geometry_match_text(text),
            ),
            group_index=0,
            line_index_in_group=index,
            spatial_score=1.0,
            geometry_relation="line_region",
        )
        for index, text in enumerate(texts)
    ]
    return lines, window


def run(lines, window, staged, engine=candidates):
    if staged and hasattr(engine, "try_exact_line_mapping"):
        selected = engine.try_exact_line_mapping(lines, token_window=window)
        if selected is not None:
            return len(selected), selected
    rows = engine.line_span_candidates_for_lines(
        lines, line_offsets=range(len(lines)), token_window=window
    )
    return sum(map(len, rows)), select_monotonic_line_candidates(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        help="Optional git revision containing the original candidate algorithm; checks full candidate and mapping equivalence.",
    )
    args = parser.parse_args()
    engines = [("current", candidates)]
    if args.reference:
        name = "doc_processing.layout.alignment._benchmark_reference_candidates"
        legacy = types.ModuleType(name)
        legacy.__package__ = "doc_processing.layout.alignment"
        sys.modules[name] = legacy
        source = subprocess.check_output(
            [
                "git",
                "show",
                f"{args.reference}:backend/doc_processing/layout/alignment/line_span_candidates.py",
            ],
            text=True,
        )
        exec(compile(source, "<reference candidates>", "exec"), legacy.__dict__)
        engines.insert(0, ("reference", legacy))
    # Imports and scorer warmup excluded. Count, timing and memory passes are separate.
    scoring.score_statements("warm scorer", "warm score")
    for name, markdown, texts in fixtures():
        lines, window = make_inputs(markdown, texts)
        if args.reference:
            kwargs = dict(line_offsets=range(len(lines)), token_window=window)
            expected = engines[0][1].line_span_candidates_for_lines(lines, **kwargs)
            actual = candidates.line_span_candidates_for_lines(lines, **kwargs)
            assert actual == expected, f"candidate mismatch: {name}"
            assert run(lines, window, True)[1] == select_monotonic_line_candidates(
                expected
            ), f"mapping mismatch: {name}"
        for engine_name, engine in engines:
            for staged in (False, True) if engine_name == "current" else (False,):
                scoring._similarity_scores.cache_clear()
                target, scorer = (
                    (engine, "similarity_ratios")
                    if hasattr(engine, "similarity_ratios")
                    else (scoring, "_similarity_scores")
                )
                with patch.object(target, scorer, wraps=getattr(target, scorer)) as spy:
                    run(lines, window, staged, engine)
                    calls = spy.call_count
                scoring._similarity_scores.cache_clear()
                times = []
                caches = []
                for _ in range(3):
                    start = time.perf_counter()
                    retained, selected = run(lines, window, staged, engine)
                    times.append((time.perf_counter() - start) * 1000)
                    caches.append(scoring._similarity_scores.cache_info()._asdict())
                scoring._similarity_scores.cache_clear()
                gc.collect()
                tracemalloc.start()
                run(lines, window, staged, engine)
                gc.collect()
                current, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                print(
                    json.dumps(
                        dict(
                            fixture=name,
                            engine=engine_name,
                            staged=staged,
                            cold_ms=round(times[0], 3),
                            warm_median_ms=round(statistics.median(times[1:]), 3),
                            calls=calls,
                            retained=retained,
                            selected=[
                                None
                                if item is None
                                else [
                                    item.token_start,
                                    item.token_end,
                                    item.raw_start,
                                    item.raw_end,
                                    item.score,
                                    item.mode,
                                ]
                                for item in selected
                            ],
                            cache_cold=caches[0],
                            cache_after_three=caches[-1],
                            current_kib=round(current / 1024, 1),
                            peak_kib=round(peak / 1024, 1),
                        )
                    )
                )


if __name__ == "__main__":
    main()
