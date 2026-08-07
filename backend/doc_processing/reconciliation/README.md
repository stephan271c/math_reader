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
  -> include-order OCR bounds from trustworthy paired/located anchors
  -> containment, union, standalone TeX, and LLM reservation subtraction
  -> final document order and contiguous system numbers
  -> residual midpoint partition of final Markdown spans
  -> one proof admission per candidate through the TeX-to-final mapping
  -> canonical TeX proof publication or deterministic LLM fallback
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
- Every chosen row owns at most one nonempty Markdown fragment. Unlocated usable
  TeX remains a statement with null geometry.
- TeX source spans are provenance, not Markdown/PDF geometry.
- Final canonical spans are ordered and nonoverlapping. Midpoint partitioning
  cannot create, merge, relabel, or delete identities.
- `tex_to_final_index` uses original extraction indices, so proof/reference
  consumers cannot confuse a filtered TeX position with its source identity.
- A usable TeX proof always wins for a TeX-represented final row. Missing,
  ignored, or conflicting TeX proofs retain the LLM proof; LLM-only rows never
  acquire proofs through ignored TeX.
- `system_number` is assigned only after final document ordering and is separate
  from the author-visible number.

Use package-level `reconcile_statements()` for a complete OCR document. The live
pipeline calls the admitted-location variant after its part-local LLM location
boundary; missing LLM locations are not globally resurrected into another part.
