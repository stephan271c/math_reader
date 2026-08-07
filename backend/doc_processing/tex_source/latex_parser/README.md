# TeX Parser Facts

This package converts source-aware LaTeX structure into typed, parser-local
facts for statements, equations, labels, and reference targets. It sits between
the conservative scanners in `latex_utils/` and the canonical assembly in
`extraction.py`, preserving raw source coordinates even when recognition uses a
normalized structural representation.

The package does not select source files, expand include occurrences, compile
AUX data, construct final public contracts, render statements, or resolve
reference mentions. Those responsibilities remain in the parent extraction
orchestrator, `display_projection.py`, and the sibling `reference_linking/`
package.

## Structure

- `statement_extraction.py`: extracts theorem-like statement and proof
  boundaries, maps normalized spans back to raw TeX, and associates equations
  contained by statements or their attached proofs. `parse_statement_facts()`
  is the primary statement entry point.
- `equation_candidates.py`: emits labelled or visibly numbered equation facts
  outside statement and proof spans. It can reuse the same
  `LatexDocumentScan` as statement extraction.
- `label_occurrences.py`: performs the reusable raw-source pass over
  uncommented `\label` commands, retaining exact offsets and line context.
- `non_math_labels.py`: classifies section-, figure-, table-, item-, and other
  non-math label scopes and creates optional concrete target facts.
- `label_index.py`: creates broad generic-label fallback facts for labels not
  ultimately represented by a more specific target.
- `reference_object_facts.py`: defines and validates the common
  `ParsedReferenceObjectFact` boundary used by equation, label, non-math, and
  bibliography collectors.
- `reference_linking.py`: combines canonical statements and parser targets into
  the target index consumed by the separate mention resolver.

The package `__init__.py` does not aggregate these APIs; callers import the
concrete module that owns the operation.

## How it works

The parent preparation pipeline coordinates the parsers in this order:

1. Statement utilities normalize recognized structure and syntax utilities
   build one shared scan for each reachable TeX file.
2. `parse_prepared_statement_facts()` selects statement and proof environments,
   projects their spans back to raw source, and records contained equations.
3. Statement and proof spans become exclusion ranges for standalone equation
   extraction, preventing one equation from being owned both as standalone and
   as statement content.
4. A single raw-label pass feeds non-math classification, concrete non-math
   objects, and the global fallback label index.
5. `extraction.py` combines these facts with bibliography facts, expands them
   across repeated include occurrences, enriches them with optional AUX data,
   and constructs canonical statements and reference targets.
6. The target-index adapter combines those targets with statement reference
   facts; mention resolution happens after this package's work is complete.

## Usage

Application code should normally use `prepare_tex_directory()`,
`finalize_tex_analysis()`, or `extract_tex_directory()` from the parent module.
Direct parser calls are intended for focused extraction work and tests.

For the coordinated path, pass raw source and the graph-level environment
discovery to `prepare_statement_parse_input()`, then consume the result with
`parse_prepared_statement_facts()` and reuse its normalized source, boundary map,
line index, and structural scan for equation extraction. The convenience
`parse_statement_facts()` accepts raw TeX and applies the built-in environment
policy. Pass precomputed raw line indexes and source comment masks to equation
and label discovery when those indexes already exist.

## Key invariants

- Structural recognition may use normalized TeX, but emitted raw text, character
  spans, and line spans refer to the original source. A boundary map must have
  exactly one more entry than the normalized text has characters.
- Source character spans are zero-based and half-open; line numbers are
  one-based. `ParsedReferenceObjectFact` rejects incomplete or inconsistent
  source metadata at construction, and canonical assembly verifies it against
  the loaded source again.
- Parser facts describe semantic source objects, not include occurrences.
  Repeated-source expansion and document-position assignment belong to
  `extraction.py`.
- Equations inside statements or attached proofs are recorded on every
  containing statement fact and excluded from standalone equation candidates.
  Their labels do not become the owning statement's primary label.
- Raw label discovery ignores commented commands, preserves source order and
  spelling after canonical validation, and retains duplicate occurrences when
  they represent distinct source locations.
- Generic label targets are fallbacks. Canonical assembly suppresses them when
  a statement, equation, or concrete non-math target already classifies the
  same label.
- Parsers retain candidates and ambiguity for the downstream target index and
  mention resolver rather than guessing policy decisions here.
