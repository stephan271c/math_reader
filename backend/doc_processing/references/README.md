# Reference Resolution

This package turns references extracted from mathematical statements and proofs
into a canonical graph. It validates inputs, resolves statement and equation
targets, builds reverse `used_by` links, records statistics, and can merge
authoritative evidence from a reconciled TeX source graph.

Raw LaTeX recognition and shared syntax normalization belong to
`doc_processing.latex_utils.references`; TeX mention-to-target linking belongs
to `doc_processing.tex_source.reference_linking`. Extraction, reconciliation,
persistence, and audit policy remain outside this package.

## Structure

- `resolver.py` is the primary orchestration boundary: it admits statement
  payloads, builds indexes, resolves references, and offers in-memory and
  part-directory entry points.
- `contracts.py`, `identity.py`, `resolution_state.py`, and `signatures.py`
  define strict payload admission, canonical target identities, coherent
  scalar/multi-target state, and comparison signatures.
- `absolute.py`, `context.py`, and `traversal.py` materialize grouped variants
  and resolve absolute statement references using typed identities, locality,
  direction, and source evidence.
- `equation_locator.py`, `equations.py`, and `equation_link.py` normalize equation
  locators and keep semantic ownership separate from PDF geometry evidence.
- `resolved_graph.py` owns forward references during staged processing,
  applies corrections and deduplication, rebuilds reverse links, and publishes
  detached payloads.
- `tex_overlay.py` projects reconciled TeX equation evidence and statement edges
  onto a base graph, recording corroboration, correction, append, or conflict
  decisions.
- `classification.py`, `resolution_diagnostics.py`, `stats.py`, `summary.py`,
  and `results.py` provide classifications, diagnostics, and result summaries.

The package-level `__init__.py` deliberately does not provide an umbrella API;
callers import the concrete module that owns the required contract.

## How it works

```text
normalized statements and extracted references
  -> strict resolver payloads and materialized variants
  -> identity indexes -> absolute and equation resolution
  -> owned ResolvedReferenceGraph -> optional reconciled TeX projection
  -> detached statements, used_by links, diagnostics, and summary
```

`resolve_reference_graph()` retains graph ownership so the extraction pipeline
can apply TeX evidence before publication. `resolve_references()` immediately
publishes one detached statement list. The research adapter
`reference_files.resolve_directory()` loads
normalized `*_part_*.json` files, optionally discovers a bbox artifact, and
returns resolved statements with a run summary.

Non-absolute references retain explicit unresolved or deferred state. Absolute
references use distinct author-label and system-number indexes. Equation links
combine semantic targets with independently resolved PDF geometry.

## Usage

Application pipelines should prefer `resolve_reference_graph()` when another
trusted evidence source must modify the graph before publication. Use
`project_reconciled_tex_equation_evidence()` before base OCR resolution and
`project_reconciled_tex_statement_reference_graph()` afterward when a
`TexExtractionResult` and `ReconciliationResult` are available.

Use `resolve_references()` for standalone normalized payloads and
`doc_processing.research_pipeline.s05_postprocess.reference_files.resolve_directory()`
for research part-file workflows. Pass validated
statement/reference mappings through the contract builders; do not mutate graph
entries or publish their internal payload snapshots directly.

## Key invariants

- Statement indices are strict, unique integers. Base resolution accepts sparse
  indices; reconciled TeX graph projection requires contiguous zero-based final
  indices supplied by reconciliation.
- Visible author labels and generated system numbers are separate namespaces.
  Source-label identity and normalized display locators must not be conflated.
- A resolved state's primary index must belong to its deduplicated target set;
  `resolved_indices` appears only for multi-target resolution, while
  `resolved_index` remains the compatibility primary.
- Materialization, graph ownership, and publication detach nested payload state.
  Mutating an input or published mapping must not change retained graph state.
- Citations are analysis evidence but never statement-graph edges. Final graph
  cleanup removes non-citation self-links, deduplicates targets, and rebuilds
  `used_by` from retained forward statement edges.
- Equation semantic resolution and geometry resolution are independent.
  Suggested global bbox matches are not promoted to confirmed ownership, and
  legacy flat fields are compatibility projections of the typed link contract.
- TeX projection may corroborate, uniquely correct, or append an edge. Ambiguous
  or conflicting evidence remains explicit, and failed application must not
  partially mutate the live base graph.
- Statistics and summaries are detached stable contracts whose complete counter
  vocabulary is retained even when individual counts are zero.
