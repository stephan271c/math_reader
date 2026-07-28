# Production statement repair replay runbook

The replay is an offline measurement of the fixed production reconciler. It
does not select a policy and must not call a provider. Build a bounded,
paper-disjoint JSONL input from canonical local TeX, OCR Markdown, and resolved
statement data. Every selected paper contributes every TeX row; every row gets
a complete reviewed label or remains visibly present in `review_queue.json`.

Real inputs and results are evidence, not source. Keep the reconstructed input
under `artifacts/production_statement_repair_replay/<run-id>/inputs/`, write the
immutable output bundle to a sibling `output/` directory, and keep any narrative
comparison under `reports/production_statement_repair_replay/<run-id>/`. These
trees are ignored and must remain absent from `git ls-files`.

From `backend`, activate `.venv` and run the module with fixed identities and
the exact local input roots:

```bash
source .venv/bin/activate
uv run python -m doc_processing.research_pipeline.s06_analysis.production_statement_repair_replay \
  --papers-jsonl ../artifacts/production_statement_repair_replay/<run-id>/inputs/papers.jsonl \
  --labels-jsonl ../artifacts/production_statement_repair_replay/<run-id>/inputs/labels.jsonl \
  --output-dir ../artifacts/production_statement_repair_replay/<run-id>/output \
  --input-root ../data \
  --input-root ../processed_data \
  --input-root ../processed_output \
  --run-id <run-id> \
  --code-version <commit-or-tree-identity> \
  --exclusion 'no live providers'
```

The runner invokes the current production reconciler, which owns linking,
body repair, shared body-only application, final-union order, and TeX-to-final
mapping. It runs the fixed input twice before writing. Verify the bundle with
`sha256sum --check SHA256SUMS`, inspect the per-split confusion counts and
structural observations, and do not call the run complete while the review
queue is non-empty.

Historical research metrics used a different candidate universe and assignment
semantics, so they are context rather than a directly comparable after table.
Record any comparison and the exact reproduction command only in the ignored
run report and bundle.
