# Statement reconciliation

This package produces one ordered union from admitted LLM statements, optional
render-admitted TeX statements, and OCR Markdown fragments. Statement identity is
finished here; PDF geometry and reference publication consume the validated
result later.

## Workflow

```text
LLM rows + OCR Markdown [+ TexExtractionResult]
  -> one render-admission and author-number decision per TeX row
  -> content/order pairing of usable TeX with LLM rows
  -> paired LLM location hints and strict TeX OCR admission
  -> include-order bounds from accepted TeX statement spans only
  -> containment, union, standalone TeX, and LLM reservation subtraction
  -> final document order and contiguous system numbers
  -> residual pairwise partition or ambiguous-geometry abstention
  -> one proof admission per candidate through the TeX-to-final mapping
  -> TeX-position-ordered proof search with incremental accepted proof anchors
  -> canonical TeX proof publication by resolved owner or deterministic LLM fallback
  -> ReconciliationResult
```

`reconciler.py` owns this orchestration. `statement_linker.py` performs only
content/order pairing. `statement_identity.py` mechanically publishes LLM or
TeX-owned identity. `source_order.py` plans typed include-order OCR bounds and
`location.py` applies them without changing content gates. `intervals.py`
partitions residual geometry overlap, and `proof_reconciliation.py` separately
admits proof artifacts and publishes canonical proofs only to represented
owners. `_state.py` contains the
three private row shapes used while assembling the union. `observability.py`
derives bounded counts from the completed result.

## Invariants

- Ignored TeX is absent from pairing, reservations, standalone rows, proofs, and
  references.
- TeX type owns every TeX-represented final row. Author numbering is explicitly
  `known`, `unnumbered`, or `unknown`; it is not a render-admission cascade.
- OCR headings are location structure only and never identity evidence.
- `TexDocumentPosition`, including `source_occurrence`, is the only TeX ordering
  coordinate. Filenames and cross-file raw offsets never order OCR searches.
- Two trustworthy monotonic anchors are a hard bracket; failed content matching
  inside it retains strict TeX text with null geometry and does not widen.
- Paired LLM spans are hints, never anchors. Only a strict accepted TeX statement
  or proof span may constrain a later occurrence; failed and invalidated spans
  leave no provisional authority behind.
- Every chosen row owns at most one nonempty Markdown fragment. Unlocated usable
  TeX remains a statement with null geometry.
- TeX source spans are provenance, not Markdown/PDF geometry.
- Final canonical spans are ordered, nonoverlapping subsets of their admitted
  fragments. Pairwise overlap uses an intersection midpoint. True three-way
  overlap or an infeasible monotonic partition drops only geometry; it cannot
  create, merge, relabel, or delete identities.
- `tex_to_final_index` uses original extraction indices, so proof/reference
  consumers cannot confuse a filtered TeX position with its source identity.
- A usable TeX proof always wins for a TeX-represented final row. Missing,
  ignored, or conflicting TeX proofs retain the LLM proof; LLM-only rows never
  acquire proofs through ignored TeX.
- Proofs are searched in their own include-expanded order, and each accepted
  proof anchors later proof searches without changing its resolved final owner.
- `system_number` is assigned only after final document ordering and is separate
  from the author-visible number.

## Public entry points

Both package-level entry points use the same reconciliation implementation:

- `reconcile_statements()` accepts raw LLM rows and optional `llm_spans` against
  a complete OCR document. It validates and admits the supplied spans, then may
  search the document for missing or rejected LLM locations.
- `reconcile_admitted_statements()` accepts extraction-owned location authority
  after the caller's location boundary. The live pipeline uses it after locating
  LLM rows within their originating parts. Its `llm_locations` must contain
  already-admitted `CanonicalStatementLocation`, selected best-effort
  `SpanLocationEvidence`, with document-relative offsets into the same `markdown_text`.
  Represent missing, rejected, or unlocated evidence by `None` or an omitted
  mapping entry. Statements and mappings share contiguous zero-based
  indices. Pass corresponding `llm_location_results` to preserve row suppression
  decisions; omission means there are no suppression decisions to carry.

The admitted entry point never searches again for missing, rejected, or
unlocated LLM evidence. A match elsewhere in the document cannot resurrect a
location rejected by part-local extraction. This no-relocation invariant applies
to LLM search; ordinary TeX admission, pairing, fragment partitioning, and proof
reconciliation still apply, including independently admitted TeX geometry.

Location value types remain in `extraction.statement_location`: canonical
admission uses extraction evidence policy, and row results retain prepared
search scopes, proof decisions, recovery candidates, and evidence atoms. This
entry point consumes those producer-owned contracts without repeating admission.
