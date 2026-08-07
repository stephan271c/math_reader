# PDF Text Selection

This package maps user-selected PDF rectangles to canonical OCR Markdown and builds durable page-sharded OCR/PDF alignment records.
It validates and indexes stored shards,
then resolves selected PDF lines into aligned Markdown, mixed Markdown/raw text, or
an explicit raw-PDF fallback.

The sibling `layout` package owns OCR/PDF artifact contracts and correspondence
evidence. Database storage, cache freshness, and API request/response translation
belong to `app.documents`; statement-context expansion is later application
post-processing and never changes this package's source-offset decision.

## Structure

- `alignment_source.py`: the immutable canonical OCR snapshot and owning pipeline
  generation used by an alignment build.
- `alignment.py`: build-time composition. It uses page-local layout alignment,
  attaches fragment offsets and provenance to PDF line records, and emits one
  `AlignmentPageShard` per PDF page.
- `shards.py`: versioned persisted JSON contracts, strict shard/read-model
  hydration, page summaries, and `SelectionAlignmentIndex` lookups by Markdown span.
- `resolution.py`: validates canonical selection geometry, admits PDF lines by
  rectangle overlap, assembles mapped fragments with raw-line fallback, and returns
  `SelectionResolutionResult` plus canonical debug evidence.
- `raw_edge_policy.py`: directional raw-selection-to-Markdown comparison. A single
  monotonic token correspondence decides whether to keep aligned text, splice safe
  raw edges, preserve trusted inpainting, or fall back to raw text.

The main build entry point is `iter_alignment_page_shards()`; runtime uses
`resolve_from_alignment_index()` over a hydrated `SelectionAlignmentIndex`.

## How it works

```text
canonical OCR Markdown + OCR blocks + source PDF/PDF line index
    -> pipeline-generation ownership and page-local layout fragment evidence
    -> versioned AlignmentPageShard records with PDF lines and Markdown offsets
    -> persisted rows hydrated into SelectionAlignmentIndex
    -> page rectangles select ordered PDF lines
    -> mapped Markdown fragments + explicit raw-line fallbacks
    -> directional raw-edge policy
    -> SelectionResolutionResult
```

Alignment construction retains every PDF line, including unmapped lines, so runtime
resolution can preserve raw text when Markdown evidence is absent. Resolution groups
lines by canonical rectangle ownership, stitches only ordered compatible anchors,
and returns `None` when no alignment line intersects the selection.

## Usage

Application code normally builds and loads shards through
`app.documents.alignment.service.AlignmentIndexService`, which verifies persisted
coverage and the current pipeline generation. It then calls selection resolution
through `app.documents.selection.resolution.SelectionResolutionService`.

Framework-neutral callers with validated artifacts can use the lower-level API:

```python
source = AlignmentSourceSnapshot(
    content=ocr_content,
    pipeline_generation_id=pipeline_generation_id,
)
shards = tuple(iter_alignment_page_shards(
    document_id=document_id, source=source, pdf_line_index=pdf_line_index
))
index = SelectionAlignmentIndex.from_page_shards(shards)
result = resolve_from_alignment_index(
    alignment=index, pages=selection_geometry,
    raw_text=selected_pdf_text, markdown_text=ocr_content.markdown,
)
```

Use typed `SelectionGeometry`, `SelectionPageGeometry`, and `SelectionRectGeometry`
values at the runtime boundary. Raw persisted dictionaries are accepted for narrow
compatibility paths, but application reads should hydrate current page shards first.

## Key invariants

- Each build and persisted page shard carries the UUID of the pipeline generation
  that owns its canonical OCR and PDF-line artifacts.
- A full build requires readable, non-empty PDF bytes, matching PDF/OCR page counts,
  and contiguous zero-based page identities. Contradictory blank-page evidence fails.
- Shard, alignment, layout-policy, normalization-profile, and PDF-line-index
  versions are persisted contracts; current readers reject stale versions or a
  pipeline-generation mismatch.
- Page, block, line, and global-line identities are zero-based. Markdown offsets are
  exact half-open spans; selection rectangles use finite `pdf_page` coordinates.
- Stored row summaries and shard JSON must agree on page identity, line counts,
  mapping bounds, confidence, and versions before lines are exposed; the row must
  also belong to the expected pipeline generation.
- Each selected line belongs to one canonical rectangle group, duplicate rectangles
  cannot duplicate output, and final text remains in document order.
- Mapped Markdown is trusted only when directional evidence explains the raw
  selection. Missing raw middle content, unsafe excess, crossing anchors, and
  unrelated candidates fall back rather than fabricating continuity.
- `text_match_score` is compatibility telemetry; it is never an input to the
  directional selection policy.
