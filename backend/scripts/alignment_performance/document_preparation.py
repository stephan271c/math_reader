"""Bounded document preparation benchmark; run from backend with PYTHONPATH=.

Synthetic 40-line pages use non-contiguous canonical IDs and compact direct
mappings. A local SQLite fixture separates raw SQL row retrieval from JSON
parsing; it does not estimate PostgreSQL/network/ORM costs. The first preparation
and three repeated preparations all decode fresh inputs. A separate warm-source
pass excludes decoding and PdfLineIndex construction, matching the audit's shard
hydration experiment. Tracemalloc runs separately from timing. No app cache or
instrumentation is installed.
"""

from __future__ import annotations

import argparse
import gc
import json
import sqlite3
import statistics
import time
import tracemalloc
from uuid import UUID

from doc_processing.layout.artifacts.pdf_line_index import PdfLineIndex
from doc_processing.selection.shards import AlignmentPageShard, SelectionAlignmentIndex

GENERATION = UUID("00000000-0000-4000-8000-000000000001")


def fixture(page_count: int, lines_per_page: int):
    pages = [{"page_index": p, "width": 600, "height": 800} for p in range(page_count)]
    lines = []
    shards = []
    text = []
    offset = 0
    for page in range(page_count):
        mappings = []
        for line in range(lines_per_page):
            value = f"Page {page} canonical line {line}."
            global_id = (page * lines_per_page + line) * 3 + 7
            lines.append(
                {
                    "page_index": page,
                    "block_index": 0,
                    "line_index": line,
                    "global_line_index": global_id,
                    "bbox_2d": [10, line * 15, 500, line * 15 + 10],
                    "text": value,
                    "norm": value.lower(),
                }
            )
            mappings.append(
                {
                    "markdown_start": offset,
                    "markdown_end": offset + len(value),
                    "global_pdf_line_index": global_id,
                }
            )
            text.append(value)
            offset += len(value) + 1
        shards.append({"mappings": mappings})
    return {"pages": pages, "lines": lines}, "\n".join(text), shards


def hydrate(canonical, markdown, payloads):
    return tuple(
        AlignmentPageShard(
            page_index=page,
            alignment_json=payload,
            pipeline_generation_id=GENERATION,
            ocr_revision=1,
            pdf_line_index=canonical,
            markdown_text=markdown,
        )
        for page, payload in enumerate(payloads)
    )


def run(page_count: int, lines_per_page: int, repetitions: int):
    payload, markdown, shard_payloads = fixture(page_count, lines_per_page)
    database = sqlite3.connect(":memory:")
    database.execute("CREATE TABLE source (markdown TEXT, line_index TEXT)")
    database.execute(
        "INSERT INTO source VALUES (?, ?)", (markdown, json.dumps(payload))
    )
    database.execute("CREATE TABLE shards (page INTEGER, payload TEXT)")
    database.executemany(
        "INSERT INTO shards VALUES (?, ?)",
        ((page, json.dumps(shard)) for page, shard in enumerate(shard_payloads)),
    )

    def prepare():
        measurements = {}
        start = time.perf_counter()
        row = database.execute("SELECT markdown, line_index FROM source").fetchone()
        measurements["source_sql_ms"] = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        rows = database.execute("SELECT payload FROM shards ORDER BY page").fetchall()
        measurements["shard_sql_ms"] = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        decoded = json.loads(row[1])
        measurements["source_json_ms"] = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        shards = [json.loads(item[0]) for item in rows]
        measurements["shard_json_ms"] = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        canonical = PdfLineIndex.from_payload(decoded)
        measurements["canonical_index_ms"] = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        hydrated = hydrate(canonical, row[0], shards)
        measurements["hydration_ms"] = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        index = SelectionAlignmentIndex.from_page_shards(hydrated)
        measurements["span_index_ms"] = (time.perf_counter() - start) * 1000
        assert len(index.lines) == page_count * lines_per_page
        return measurements, (canonical, index)

    cold, _ = prepare()
    repeated = [prepare()[0] for _ in range(repetitions)]
    canonical = PdfLineIndex.from_payload(payload)
    hydration_times = []
    span_times = []
    for _ in range(repetitions):
        start = time.perf_counter()
        hydrated = hydrate(canonical, markdown, shard_payloads)
        hydration_times.append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        SelectionAlignmentIndex.from_page_shards(hydrated)
        span_times.append((time.perf_counter() - start) * 1000)
    gc.collect()
    tracemalloc.start()
    _, retained = prepare()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert retained
    database.close()
    return {
        "pages": page_count,
        "lines": page_count * lines_per_page,
        "cold": {key: round(value, 3) for key, value in cold.items()},
        "repeated_median": {
            key: round(statistics.median(item[key] for item in repeated), 3)
            for key in cold
        },
        "warm_source_hydration_ms": round(statistics.median(hydration_times), 3),
        "warm_source_span_ms": round(statistics.median(span_times), 3),
        "prepared_retained_mib": round(current / 1024**2, 3),
        "preparation_peak_mib": round(peak / 1024**2, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", nargs="+", type=int, default=[50, 100, 200, 400])
    parser.add_argument("--lines-per-page", type=int, default=40)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if min(*args.pages, args.lines_per_page, args.repetitions) < 1:
        parser.error("all sizes must be positive")
    for pages in args.pages:
        print(json.dumps(run(pages, args.lines_per_page, args.repetitions)), flush=True)


if __name__ == "__main__":
    main()
