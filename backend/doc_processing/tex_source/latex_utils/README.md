# TeX Source Utilities

This package contains the source-aware LaTeX helpers behind deterministic TeX
extraction. It exposes conservative syntax scans, statement structure
normalization, bibliography discovery, and reference-mention parsing while
preserving enough source identity to publish accurate spans later in the pipeline.

It does not select the TeX root, assemble public extraction contracts, decide proof
ownership, or resolve mentions to targets. Those responsibilities live in
`source_graph.py`, `extraction.py`, `latex_parser/`, and `reference_linking/`.
Reusable vocabulary and normalization shared with non-source workflows live in the
sibling `doc_processing.latex_utils` package.

## Structure

- `syntax/`: offset-preserving scanners for comments, macro definitions, protected
  regions, math spans, and caller-selected environments. `scan_latex_document()` is
  the primary structural entry point.
- `statements/`: discovers theorem-like environments, normalizes supported aliases
  and shorthand endings, splits proofs, and provides raw line-context helpers.
- `references/mentions.py`: turns TeX commands, citations, equation locators, and
  policy-enabled prose references into parser-local `ReferenceMention` values.
- `references/bibliography.py`: gathers concrete bibliography candidates from
  inline `\bibitem` entries and contained `.bbl` and `.bib` files, recording which
  representations belong to the selected compilation. `BibliographyRegistry`
  retains both a first-precedence mapping and all candidate occurrences.

The package-level `__init__.py` is intentionally empty. Callers import the concrete
module that owns an operation rather than relying on a broad re-exported API.

## How it works

`extraction.prepare_tex_directory()` coordinates these helpers over the reachable
source graph:

1. Statement utilities discover local theorem declarations and normalize supported
   structural aliases, producing normalized text plus a normalized-to-raw boundary
   map.
2. Syntax utilities scan each normalized file once for statement, proof, equation,
   definition, comment, and protected regions.
3. `latex_parser` consumes that shared scan to extract statement, proof, equation,
   and label facts, then projects their locations back to the unmodified source.
4. Reference utilities parse mentions from statement and proof text and build
   bibliography target candidates from source and compilation artifacts.
5. `extraction.finalize_tex_analysis()` enriches those facts with optional AUX data;
   the neighboring linking package performs conservative target resolution.

The normalized representation is a structural aid only. Public raw TeX and source
spans come from the original source files.

## Usage

Application code should normally call `prepare_tex_directory()`,
`finalize_tex_analysis()`, or `extract_tex_directory()` in the parent extraction
module. Direct use is appropriate for parser work and focused tests:

- use `scan_latex_document()` when statement and equation consumers can share one
  scan;
- use `discover_statement_environment_types()` and
  `normalize_latex_structure_aliases_with_map()` as a pair during preparation;
- use `extract_reference_mentions_from_text()` with an explicit `ReferencePolicy`;
- use `extract_bibliography_registry()` when source graph and source-coordinate
  evidence are available.

`parse_reference_mention()` is for one already-isolated mention. It does not search
an arbitrary document or resolve the returned mention.

## Key invariants

- Source spans are zero-based, half-open ranges. Normalized text has exactly one
  more raw boundary than characters, so both ends of every span can be projected.
- Scanning is best-effort and deliberately does not implement general TeX macro
  expansion. Unsupported or ambiguous constructs remain opaque or are skipped.
- Comments, definitions, math, and protected environments take precedence over
  apparent structural tokens inside them.
- Textual reference recognition is controlled by `ReferencePolicy`; extraction and
  resolution remain separate so ambiguous or out-of-scope mentions stay visible.
- Bibliography keys preserve source spelling. Case-insensitive fallback is accepted
  only when unambiguous, and duplicate concrete occurrences remain separate unless
  the selected compilation proves compatible representations.
- Bibliography file identities are relative to the source root; unsafe paths and
  symlink escapes are not admitted as bibliography sources.
