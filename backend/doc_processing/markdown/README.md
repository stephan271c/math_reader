# Markdown Structure and Chunking

This package provides source-preserving Markdown scans, structure, and chunk
plans. It keeps headings, fenced code, math, and statement-like units intact
while retaining exact offsets into the original OCR Markdown.

It is not a full CommonMark renderer or abstract syntax tree. Link and footnote
definition ownership, HTML blocks, tables, and complex list semantics remain
outside its scope, as do retrieval metadata, PDF geometry, and statement
extraction itself.

## Structure

- `parsing.py`: reads physical source lines, implements CommonMark-style fence
  probes, and creates sentence-like source spans used by layout and selection
  matching. Fenced blocks and display-math blocks remain single units.
- `scanning.py`: performs the canonical line-role pass for YAML front matter,
  fences, ATX and Setext headings, thematic breaks, blanks, and content.
  `scan_markdown()` is the lowest shared structural entry point.
- `structure.py`: derives blocks, heading-scoped sections, legal boundaries, and
  fence protection from a `MarkdownScan`.
- `planning.py`: adds `$...$` and `$$...$$` math protection, caller-supplied
  protected spans, recursive boundary selection, small-chunk merging, and the
  bounded theorem/proof grouping used by file splitting. `build_chunk_plan()`
  is the primary generic planning API.
- `splitting.py`: turns a `MarkdownStructure` into source-backed `SplitChunk`
  values, writes chunk files, and provides the command-line file splitter.

The package-level `__init__.py` intentionally re-exports nothing; import the
concrete module that owns the required operation.

## How it works

```text
original Markdown
    -> one line-role scan
    -> blocks + sections + prioritized boundary offsets
    -> fence/math/caller protection
    -> recursive legal cuts, then minimum-size merging
    -> half-open source spans over the unchanged text
```

There are two related chunking paths. Retrieval calls `build_chunk_plan()` and
passes validated statement/proof ranges as extra protected spans. OCR statement
extraction and the file-splitting CLI call `parse_markdown_structure()` followed
by `split_markdown_structure_to_chunks()`, which also groups recognizable
theorem, proof, and case paragraphs within explicit size and paragraph-count
guards.

Sentence splitting is a narrower entry point: layout and selection resolution
use `split_markdown_sentences()` for local context. Reconciliation uses
`scan_markdown()` directly without running the chunk planner.

## Usage

Use `build_chunk_plan()` when a consumer needs spans plus the boundary and
protected-span context that produced them. Use `parse_markdown_structure()` when
sections or block metadata are also needed, and pass that structure to
`split_markdown_structure_to_chunks()` for extraction-style chunks.

The file-oriented wrapper is `split_markdown_file_to_files()`. From `backend`,
the CLI can preview a file or recursive directory split without writing:

```sh
source .venv/bin/activate
python -m doc_processing.markdown.splitting INPUT_PATH --dry-run
```

## Key invariants

- All source positions are zero-based, half-open character offsets into the
  exact input string. A returned span or section source slice must equal the
  corresponding substring; splitting validates non-empty sections before use.
- Scanning classifies lines without rewriting text. Headings and sentence
  boundaries inside fenced code are not treated as document structure, and an
  unclosed fence remains protected through end of input.
- Boundary priority is heading, paragraph, line, then sentence by default. Cuts
  may occur at a protected span boundary, never through its interior.
- Overlapping protected spans are merged; adjacent protected spans remain
  distinct so a legal cut can separate them.
- When no legal cut can satisfy `max_chars`, the protected or indivisible unit
  is emitted whole and marked oversized rather than silently cut.
- `min_chunk_chars` may merge neighboring trimmed spans only when the combined
  result still fits `max_chars`.
- Textual theorem/proof grouping is conservative and bounded. Headings,
  thematic breaks, fences, new statement keywords, proof terminators, and
  overflow guards end the active group.
- Generic planning does not infer authoritative statement locations. Consumers
  with validated statement spans must provide them through
  `extra_protected_spans`.
