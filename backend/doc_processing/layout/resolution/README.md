# Layout Region Resolution

This package resolves document Markdown spans or fallback text into geometry a
caller can highlight. PDF-backed resolution returns page-space block and line
regions; text-only resolution returns OCR block regions without implying that
PDF geometry exists.

It sits after the sibling artifact and alignment layers. Those layers own OCR
block indexes, canonical PDF lines, coordinate conversion, and Markdown-to-line
fragment construction. Resolution owns lookup precedence, bounded text fallback,
and validation where stored region payloads meet canonical layout data. Region
types and merge helpers remain in the parent `layout` package.

## Structure

- `resolver.py`: stateful PDF-backed and text-only facades. It indexes aligned
  document fragments and combines span lookup with explicit fallback behavior.
- `matching.py`: geometry-constrained fuzzy matching from text to OCR/PDF block
  spans and rendered PDF lines, including monotonic multi-anchor selection.
- `line_region_contracts.py`: resolves a serialized `LineRegion` against the
  canonical `PdfLineIndex` and rejects identity, geometry, or provenance drift.
- `region_payloads.py`: validates externally supplied PDF and line-region lists
  before reference-resolution code consumes them.

The normal construction entry points live one level up in
`../document_layout.py`: `build_document_layout_context()` creates a PDF-backed
context from prepared artifacts, while `build_text_document_layout_context()`
creates the OCR-only variant.

## How it works

For a PDF-backed span, `LayoutRegionResolver` applies this precedence:

```text
valid Markdown offsets
    -> persisted SelectionAlignmentIndex, when available
    -> overlapping dynamically built document fragments
    -> bounded OCR-block text match in PDF page space
    -> caller-supplied statement-highlight PDF regions
    -> geometry-constrained PDF-line text match when lines are still absent
```

Persisted alignment is authoritative for covered spans and suppresses dynamic
fragment construction. Without it, initialization builds fragment spans from
the Markdown, OCR bbox index, and PDF line index, then stores them in a span
overlap index.

Line fallback first restricts candidates to lines contained by or overlapping
the supplied PDF regions. It splits prose and display math into query units,
selects a monotonic sequence of text anchors, and may include intervening lines
as inferred `anchor_closure` evidence when multiple anchors bound one passage.
A direct bounded span match is used when no anchor sequence succeeds.

The returned `ResolvedLayoutSpanRegions` records PDF regions, line regions, and
whether the PDF geometry came from `alignment`, `ocr_block`, or the explicit
`statement_highlight` fallback. `TextLayoutRegionResolver` has a smaller
contract: it returns deduplicated OCR regions for overlapping Markdown spans.

## Usage

Consumers should usually keep the context returned by `document_layout` and
call `layout_context.region_resolver.resolve_regions_for_span(...)`.

Statement enrichment and retrieval chunking use this combined result to attach
highlight regions. Selection alignment directly reuses
`match_text_to_line_regions()` and `resolve_line_region()` when building and
validating persisted page shards. Reference contracts use the payload helpers
to admit only region-shaped data at their boundary.

## Key invariants

- Markdown spans are half-open and valid only when
  `0 <= start < end <= len(document_markdown)`; invalid or boolean offsets do
  not participate in fragment lookup.
- PDF-backed resolution requires a canonical PDF line index. Text-only contexts
  expose only `ocr_1000` regions and deliberately have no PDF or line methods.
- OCR geometry remains in `ocr_1000` space until the geometry layer converts it.
  Public PDF-region payloads must explicitly declare `coordinate_space` as
  `pdf_page`.
- `global_line_index` is the canonical line-region key. Any supplied page,
  block, line, bbox, or text metadata must be valid and consistent with the
  resolved `PdfLine`; empty canonical line text may use a stored excerpt.
- Interpolation provenance is coupled: `anchor_interpolation` requires an
  inferred match and an anchor status, while an anchor status is invalid for
  any other inference reason.
- Geometry narrows repeated-text candidates before fuzzy scoring. Region merges
  deduplicate and preserve deterministic document order.
