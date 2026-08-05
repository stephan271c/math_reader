# Definitive sparse statement alignment benchmark

The supported matcher is `definitive-sparse-statement-alignment-v5`. Run its
read-only structural benchmarks from `backend`:

```text
source .venv/bin/activate
uv run python -m doc_processing.research_pipeline.s06_analysis.benchmark_statement_alignment \
  --workload sparse-large-paper --sources 598 --candidates 729
uv run python -m doc_processing.research_pipeline.s06_analysis.benchmark_statement_alignment \
  --workload dense-oversized --sources 300 --candidates 300
```

The synthetic no-anchor workload has 598 source rows and 729 candidate rows,
the shape of the observed large-paper outlier. Source and candidate vocabularies
are disjoint, so exact inverted-index retrieval admits no work from the 435,942
possible pairs. The benchmark covers the matcher only and writes nothing.
Schema v4 measures total elapsed time and traced allocation peak around the
production matcher; it does not expose unused phase profiling through the
production result contract.

On 2026-07-31, the v5 sparse-large-paper command completed in 15.290 ms with a
491,044-byte traced Python allocation peak, no retrieved pairs, and no selected
edges. The 300-by-300 dense-oversized command retrieved and admitted all 90,000
pairs, discovered one component in 177.622 ms, then abstained before assignment
search. The full matcher run took 4.049664 seconds with tracing enabled and had
a 61,505,848-byte traced Python allocation peak; evidence scoring accounted for
3.134189 seconds and component discovery for 0.177622 seconds. Its observation
retained the aggregate 90,000 retrieved-pair count without materializing a
90,000-row diagnostic payload. Its largest actual work unit was the one
90,000-edge component and all 600 connected endpoint rows received the oversized
abstention. These are benchmark artifacts, not flaky unit-test latency
assertions.

The component traversal also has a deterministic operation-count regression:
for a dense admitted component it observes each source and candidate endpoint
exactly once. Together with the benchmark phase above, this records linear
component discovery in the admitted graph rather than repeated incident-list
rescans.

## Deleted dense history

Before the hard cut, `anchored-monotonic-dense-v1` evaluated all 435,942 pairs
and 437,270 DP cells on the same shape. The recorded run took 13.315543 seconds
and had a 730,071-byte traced Python allocation peak. The sparse run was about
439 times faster on this disjoint-token shape.

That dense implementation and its benchmark entry point have been deleted.
These numbers remain solely as historical wall-clock evidence; no live matcher,
fallback, parity hook, or runtime oracle can execute the old algorithm.

The checksum-verified three-paper replay recorded before deletion retained the
same assignments while reducing full evidence evaluation from 3,129 pairs to
127 (95.94%). The definitive matcher preserves that pinned objective while also
using bounded order-independent components for untrusted order and crossing
unique exact anchors.
