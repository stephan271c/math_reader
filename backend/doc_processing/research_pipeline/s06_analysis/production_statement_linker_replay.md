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

Production statement linking has one entry point: `align_statements(...)` in
`doc_processing.matching.statement_alignment`. Trusted inputs whose unique
exact anchors do not cross use anchor-bounded sparse monotonic assignment.
Untrusted inputs, and trusted inputs whose unique exact anchors cross, use
bounded sparse order-independent components. Oversized or ambiguous components
abstain explicitly. No input disposition executes a dense solver, dense oracle,
or fallback.

Replay provenance must retain the linker and algorithm versions. When the
production `statement_matcher_diagnostics_enabled` setting is enabled, retain
only the diagnostics emitted by the current linker: `input_order_contract`,
`order_disposition`, source and candidate row counts, retrieved-pair
and admissible-edge counts, unordered- and abstained-component counts, and the
largest work-unit pair count. When that setting is disabled, diagnostics are
absent and the report does not require them.

Historical research metrics used a different candidate universe and assignment
semantics, so they are context rather than a directly comparable after table.
Record any comparison and the exact reproduction command only in the ignored
run report and bundle.

Matcher-only production behavior is owned by
`doc_processing.matching.statement_alignment`; representation-independent raw
exact-target truth, counts, scoring, paired counts, summation, and canonical
presentation are owned by
`doc_processing.research_pipeline.s06_analysis.exact_target_scoring`;
comparable-policy adapters and report preparation are owned by
`doc_processing.research_pipeline.s06_analysis.comparable_statement_evaluation`.
The failed recall-policy result is retained only as an archived 2026-07-30
result note; it is not a runnable mode of the current replay tree. Historical
paper-v2 evidence also lacks the proof, source-position, and
reference-projection fields required by this current full-reconciliation
runner.

## 20260727 v3 comparison boundary

Do not use the existing `20260727-paper-disjoint-v3` output as the direct
before-side of the shared-core cutover. Its recorded statement-linker digest is
the implementation at `9a5ecd7b`: the older stable-ID augmenting-path matcher
with only the primary content gate. It predates both the production partial
gate and the anchored monotonic production solver.

The v3 input rows remain useful as frozen evidence. Reconstructing their current
production sequence positions and comparing the production linker at
`1ca03cf5` with the shared-core adapter changed zero of 113 decisions after
excluding the intentional linker-version field. The four differences against
the older stored v3 output are prior semantic drift introduced by the partial
gate, not shared-core cutover differences:

- `tex-statement-12`: null to `2012.40067_part_002.json#2`
- `tex-statement-37`: null to `2012.40067_part_003.json#12`
- `tex-statement-46`: null to `2012.40067_part_004.json#4`
- `tex-statement-55`: null to `2012.40067_part_005.json#8`

Each pair is monotonic, is the only admissible option in both directions,
fails the historical primary recall gate, and passes the later pinned partial
gate. Therefore replay reports must identify the exact before implementation,
not treat the older v3 output as evidence of a shared-core assignment change.
