# Layout Artifacts

This package defines the provider-neutral OCR and PDF geometry artifacts consumed
by layout matching. It validates external OCR blocks, owns canonical OCR content,
builds rendered PDF line records, and derives lookup indexes over retained OCR
blocks.

Artifact persistence, pipeline-generation freshness checks, alignment policy,
and region resolution belong to the application repositories and neighboring
`alignment` and `resolution` packages. This package supplies their data contracts
and deterministic builders; it does not perform database I/O or resolve regions.

## Structure

- `ocr_blocks.py`: strict canonical OCR block schemas, provider-payload admission,
  textual-block iteration, and retained-block offsets by page.
- `ocr_content.py`: `CanonicalOcrContent`, the ownership boundary that combines
  non-empty OCR Markdown with validated page blocks and exposes safe copy or
  trusted read-only access.
- `pdf_line_index.py`: immutable PDF page/line records, JSON round-tripping,
  geometry-match text normalization, and PyMuPDF-backed page or document index
  builders.
- `bbox_index.py`: transient document-wide and page-local indexes over canonical
  OCR blocks, including normalized text and equation-tag lookup tables.

The primary ingestion entry points are `parse_external_ocr_blocks_payload()`,
`CanonicalOcrContent.from_owned()`, and `build_pdf_line_index()`. Layout consumers
usually receive hydrated `CanonicalOcrContent` and `PdfLineIndex` objects, then
build the appropriate bounding-box index for their scope.

## How it works

```text
OCR provider payload ─ admission/conversion ─ CanonicalOcrContent ─┐
source PDF bytes ───────── PyMuPDF ─────────── PdfLineIndex ───────┼─ alignment
canonical OCR blocks ─ retained-block projection ─ BboxIndex ─────┘  / resolution
```

Provider adapters normalize their output into canonical OCR pages before handing
off ownership. Ingestion separately extracts zero-based PDF page metadata and
rendered text lines from the exact source PDF. The OCR content and serialized PDF
line index are persisted together with provenance by application-layer code.

On load, persisted values are hydrated through `CanonicalOcrContent.from_persisted()`
and `PdfLineIndex.from_payload()`. Statement and equation workflows build a
document-wide OCR index; page-oriented selection alignment builds page-local
indexes while retaining document-global block identifiers.

## Usage

- Use `parse_external_ocr_blocks_payload()` at a raw provider boundary. Only
  explicitly named provider-only fields may be discarded; unknown schema fields
  remain errors.
- Use `build_pdf_line_index()` for source PDF bytes. `build_pdf_page_line_index()`
  is the lower-level entry point when the caller owns an open document and global
  line numbering.
- Use `build_document_statement_bbox_index()` for full-document statement or
  equation lookup, and `build_selection_page_geometry_bbox_index()` for one-page
  alignment work.
- Use `copy_blocks()` when mutable data must cross a consumer boundary.
  `borrow_blocks()` is for trusted process-local reads and must not be mutated.

## Key invariants

- Canonical OCR is a list of pages. Blocks use exactly the supported schema and
  labels; image content is `None`, while text, formula, and table content is a
  string with integer bounding-box and polygon coordinates.
- Retained OCR iteration skips images and blank textual blocks. Global retained
  block positions therefore differ from provider block indexes and raw page
  sequence positions.
- `CanonicalOcrContent` requires non-blank Markdown. Geometry may be partial or
  absent; empty pages preserve known page positions, and an empty page list means
  no usable page structure. Its normal constructor deep-copies caller data;
  `from_owned()` is reserved for a freshly constructed graph.
- PDF pages and lines use zero-based page indexes. Every line references a known
  page, has finite `PdfRect` geometry, and has a unique document-global line
  index; `page_to_lines` is derived rather than accepted from serialized input.
- `page_to_blocks` positions are mode-specific: document indexes point into the
  document `blocks` list, while page-local indexes point into their local list.
  Each indexed block still carries its document-global retained-block index.
- OCR block geometry and rendered PDF geometry remain separate coordinate
  sources. Scaling and cross-source alignment are responsibilities of higher
  layout layers.
