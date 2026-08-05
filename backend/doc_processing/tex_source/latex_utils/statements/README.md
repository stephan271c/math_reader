# TeX Statement Utilities

This package supplies the statement-specific normalization and boundary helpers used
by deterministic TeX source extraction. It recognizes local theorem declarations,
turns a conservative set of structural macros into parseable environment tokens,
separates statement bodies from proofs, and maps results back to the original source.

It does not build public `TexStatement` contracts, resolve references, or decide proof
ownership. Those responsibilities belong to `latex_parser/`, `extraction.py`, and
`reference_linking/`. The canonical statement vocabulary also lives in the shared
`doc_processing.latex_utils.statements` package rather than here.

## Structure

- `discovery.py`: augments the shared built-in environment vocabulary from
  `\newtheorem`, `\declaretheorem`, `\spnewtheorem`, and `\newmdtheoremenv`
  declarations found across the reachable source files.
- `aliases.py`: expands validated zero-argument environment boundary aliases and
  returns `NormalizedLatexSource`, whose boundary map projects normalized spans back
  into raw source coordinates.
- `shorthand.py`: recognizes the legacy `\et`, `\el`, `\ep`, `\ec`, and `\ed`
  environment-ending commands without rewriting conflicting active definitions.
- `proof.py`: detects explicit proof markers and conservatively splits inline or
  trailing proof text from a statement segment.
- `context.py`: converts raw offsets to one-based line numbers and extracts adjacent
  line context without crossing statement or proof delimiters.

The main integration points are `discover_statement_environments()` and
`normalize_latex_structure_aliases_with_map()` during source preparation, followed
by the proof and line helpers used by `latex_parser.statement_extraction`. Label and
equation candidate parsers also reuse the line-context helpers.

## How it works

For each selected TeX source graph, `extraction.prepare_tex_directory()` performs the
following structural pass:

1. Discover each case-sensitive source environment and its declared presentation
   title. Keep that source-facing display identity separate from the canonical
   semantic type selected by the shared statement vocabulary.
2. Normalize legacy endings and active zero-argument environment aliases in each
   source file, retaining a boundary for every position in the normalized text.
3. Let `latex_utils.syntax` scan the normalized source for statement, proof, and
   equation environments.
4. Let `latex_parser.statement_extraction` use these helpers to recover raw statement
   and proof spans, line locations, and statement-local equation containment.

The normalized text exists only to make structure visible to the parser. Extracted
text and public spans are sliced from the unmodified source through the boundary map.

## Usage

Callers within `doc_processing.tex_source` import functions from the individual
modules; the package `__init__.py` does not define a broad re-exported API. Prefer the
orchestrated `prepare_tex_directory()` or `extract_tex_*()` entry points unless
implementing or testing the TeX parser itself.

When parsing directly, pass the discovered environment list and canonical type
mapping to alias normalization, then pass the full source-type decisions to
`parse_statement_facts()` so source identity and mapping provenance are retained. If
normalization is performed separately, pass both `NormalizedLatexSource.text` and
`raw_boundaries`; dropping the map would make aliased source spans inaccurate.

## Key invariants

- Normalized and raw spans are half-open. A boundary map always has
  `len(normalized_text) + 1` entries, and `raw_span(start, end)` maps both boundaries
  without fabricating source text.
- Structural replacements are skipped in comments, macro definitions, and math.
  Alias lookup is position-sensitive, so only the active earlier definition governs
  a command use.
- A macro alias must take zero arguments and have a body that is exactly an allowed
  `\begin{...}` or `\end{...}` boundary. This package does not evaluate general TeX.
- Source environment spelling remains case-sensitive. The declared title, or the
  source environment when no title exists, is retained as the source-facing display
  identity.
- Canonical statement types use one explicit provenance: `exact` for an environment
  or title already in the canonical vocabulary, `alias` for a reviewed environment
  or title alias, and `neutral` for canonical `other`. An unknown valid declaration
  never promotes its raw environment name or a later LLM-derived type into the
  canonical field.
- Recognized declarations with malformed or unsupported literal syntax abstain from
  registering an environment and produce bounded diagnostics. Their exact aggregate
  count is retained separately from the bounded diagnostic examples.
- Proof splitting succeeds only when both statement and proof text remain. Trailing
  proofs attach only across whitespace or comments, and callers mask math and other
  structural regions before searching.
- Source positions are zero-based offsets, while returned line numbers are one-based.
  Neighbor context is blanked when the adjacent line contains a statement or proof
  delimiter.
