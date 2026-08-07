# PDF/OCR Layout Alignment

This package maps ordered OCR Markdown spans to rendered PDF lines and regions. It
combines OCR block geometry, PDF text extraction, and normalized Markdown tokens to
produce `DocumentFragmentSpan` evidence that downstream layout resolution and text
selection can consume.

The package owns correspondence and evidence construction. PDF/OCR artifact parsing
lives in `layout.artifacts`, coordinate primitives and output contracts live in the
parent `layout` package, region lookup lives in `layout.resolution`, and persisted
page-shard serialization lives in `doc_processing.selection`.

## Structure

- `fragment_span_builder.py` is the main composition layer. Its document and
  page-local builders locate OCR blocks in Markdown, align their PDF lines, and emit
  PDF-backed or text-only fragment spans.
- `candidate_lines.py` precomputes page-local spatial evidence and returns contiguous
  PDF line groups intersecting one or more OCR block regions.
- `line_span_candidates.py` generates bounded exact, compact, prefix/suffix, fuzzy,
  and optionally gapped-edge matches from PDF lines into a Markdown token window.
- `line_candidate_selection.py` selects a globally monotonic set of line-to-token
  candidates, allowing lines to remain unmatched.
- `fragment_interpolation.py` retries unmatched runs inside neighboring token anchors
  and assigns still-unresolved lines bounded inferred spans.
- `ordered_alignment.py` provides asymmetric rendered-text-to-Markdown evidence and
  ordered token-pair traces; `ordered_context.py` projects an aligned core into a
  useful local sentence or display-math envelope.
- `line_match_modes.py` is the canonical translation from candidate modes to direct
  or inferred `LineRegion` provenance.
- `alignment_policy.py` defines the stable policy, implementation, normalization,
  and provenance identifiers written into selection alignment shards.

The package `__init__.py` deliberately exposes no facade. Import the relevant module
entry point explicitly.

## How it works

```text
ordered OCR blocks + Markdown + PDF line index
    -> strict OCR-block spans in Markdown
    -> OCR geometry converted to PDF page regions
    -> spatially eligible PDF line groups
    -> scored line-to-token candidates
    -> monotonic candidate selection
    -> bounded retry/interpolation for unmatched lines
    -> occurrence cores and local context envelopes
    -> PDF-backed fragment spans (or coarse block evidence)
```

Single-block windows are tried first. Weak line evidence may expand to adjacent OCR
blocks so paragraphs or formulas split by OCR can share a token source. Gapped-edge
matching is reserved for a retry window fenced by existing anchors; it is not part of
the ordinary broad search. If useful line alignment still cannot be established, the
builder preserves coarse block evidence rather than fabricating a line match.

## Usage

`build_pdf_backed_document_fragment_spans` is the document-level entry point used by
`LayoutRegionResolver`. `build_pdf_backed_page_fragment_spans` is the page-local entry
point used while constructing persisted selection shards; callers pass and retain its
Markdown cursor across pages. The corresponding `build_text_*` functions create
OCR-only spans when no PDF-backed layout is available.

Lower-level consumers use `candidate_line_groups` for geometry-constrained text
matching, `line_span_candidates_for_lines` plus
`select_monotonic_line_candidates` for explicit line splitting, and
`ordered_token_pairs` when a decision requires pair-level directional evidence.
Types such as `PdfLineIndex`, bbox indexes, token windows, and fragment/region records
come from sibling artifact, matching, and layout contract modules.

## Key invariants

- OCR block occurrences are matched in document order. A page fallback is confined
  to its explicit floor-to-cursor interval and never rewinds the returned cursor.
- Alignment never crosses page boundaries, and selected line spans never reverse or
  overlap in Markdown token order. Mapping more lines takes priority over total score.
- Candidate populations are deterministically bounded. Raw offsets remain exact
  half-open spans into the original Markdown, including punctuation and LaTeX.
- OCR geometry remains `ocr_1000` until page metadata explicitly converts it to
  `pdf_page`; conversion does not mutate the canonical bbox index. Missing metadata
  retains OCR block evidence instead of treating OCR coordinates as PDF coordinates.
- Interpolated and fuzzy matches remain labeled as inferred evidence. Context
  envelopes must contain their occurrence core and remain inside the owning OCR block.
- Policy identifiers are persisted compatibility contracts. Behavior changes that
  invalidate existing shards require the corresponding policy or implementation
  version to change with their readers and validators.
