# Alignment performance suite

Run one case at a time from `backend`, using the repository environment:

```sh
source .venv/bin/activate
flock /tmp/math-reader-alignment-verification.lock timeout 120 uv run python -m scripts.benchmarks.alignment_performance document_preparation
flock /tmp/math-reader-alignment-verification.lock timeout 120 uv run python -m scripts.benchmarks.alignment_performance ordered_alignment --repetitions 3
flock /tmp/math-reader-alignment-verification.lock timeout 120 uv run python -m scripts.benchmarks.alignment_performance statement_search
flock /tmp/math-reader-alignment-verification.lock timeout 120 uv run python -m scripts.benchmarks.alignment_performance fuzzy_candidates
flock /tmp/math-reader-alignment-verification.lock timeout 120 uv run python -m scripts.benchmarks.alignment_performance block_preparation
flock /tmp/math-reader-alignment-verification.lock timeout 120 uv run python -m scripts.benchmarks.alignment_performance selection_expansion --sizes 100 1000 --repeats 3
```

The case modules are also individually runnable with `python -m
scripts.benchmarks.alignment_performance.<case>`. Cases print JSON/JSONL; redirect results and
profiles to `/tmp` or a separate evaluation directory, never source/runtime
artifacts. No production module imports this suite. Only harnesses/tests install
measurement spies; there are no production counters, observer parameters, or
profiling dependencies. Keep runs serial, including when multiple agents work.

| Case | Inputs and measured phases | Limits / exclusions |
|---|---|---|
| `document_preparation` | 50/100/200/400 pages, 40 lines per page; artifact JSON decode, canonical PDF index, shard hydration, span index, repeat preparation, traced memory | Synthetic artifacts and local SQLite raw-row reads; PostgreSQL/network/ORM costs are unmeasured. No cross-request cache. |
| `ordered_alignment` | Identical, one-change, divergent 50/100/200-token texts; normalization, prepared token alignment, comparison, raw-edge policy and historical evaluation-only character score | Three timing repeats by default, separate memory pass. No HTTP/database cost. |
| `statement_search` | 30,000-token absent queries; increasing unique/repeated fragment runs; cold/warm semi-global DP | Five search timing repeats; preparation excluded. Numba startup/disk cache affects cold DP and is not an optimization speedup. |
| `fuzzy_candidates` | Exact 120/360-token windows, multiline exact/noisy, repetitive and compact fixtures; exhaustive and staged selection | Separate operation counts/timing/memory. Optional `--reference <git-revision>` compares full candidate populations and selected mappings with the original algorithm. |
| `block_preparation` | 24 lines in one block; 80 fallbacks in a 2M-character document; 100 accepted block occurrences; 40 page-scoped projection owners | Five timing repeats, counts/memory separate. Each search repetition includes first lazy preparation. Streamed memory measures projection lifetime only, excluding artifacts/fuzzy candidates/SQL. |
| `selection_expansion` | Beginning/end offset and disjoint selections, increasing statement counts; actual SQL rows/queries, relationship queries, hydrated regions and comparisons | In-memory SQLite harness with production queries; not PostgreSQL production latency. Functional PostgreSQL tests verify publication and geometry contracts separately. |

Before/after observations, exact correctness commands, and architectural limits
are recorded in `todos/2154_*.md` through `todos/2159_*.md`. Timings establish
scaling on bounded synthetic fixtures; do not treat them as latency targets or
end-to-end production speedups. Defaults are deliberately small. Increase them
only within explicit time/memory bounds.
