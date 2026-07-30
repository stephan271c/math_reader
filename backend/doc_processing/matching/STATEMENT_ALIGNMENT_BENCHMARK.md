# Dense statement alignment baseline benchmark

Recorded 2026-07-30 with:

```text
cd backend
source .venv/bin/activate
uv run python -m doc_processing.matching.benchmark_statement_alignment
```

The synthetic no-anchor workload uses 598 source rows and 729 candidate rows,
matching the dimensions of the observed large-paper outlier. It deliberately
forces all 435,942 pairs through shared evidence collection and one dense DP
segment while admitting no edges. The benchmark measures the matcher only and
writes nothing.

```json
{
  "algorithm_version": "anchored-monotonic-dense-v1",
  "platform": "Linux-7.0.0-28-generic-x86_64-with-glibc2.39",
  "processor": "x86_64",
  "logical_cpu_count": 16,
  "python_version": "3.13.11",
  "source_row_count": 598,
  "candidate_row_count": 729,
  "evaluated_pair_count": 435942,
  "admissible_edge_count": 0,
  "largest_dp_segment_pair_count": 435942,
  "largest_dp_segment_cell_count": 437270,
  "elapsed_seconds": 13.315543,
  "tracemalloc_peak_bytes": 730071
}
```

This is an observability record, not a unit-test latency assertion. Peak memory
is Python allocation memory observed by `tracemalloc`; it is not process RSS.
