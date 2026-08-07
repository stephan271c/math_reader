# LaTeX Utilities

This package owns small, reusable interpretations of LaTeX-derived text: source
comment handling, comparison-oriented text cleanup, rendered-character
equivalences, statement-type vocabulary and body normalization, and reference
parsing and normalization. These contracts are shared by extraction, matching,
layout, reconciliation, statement indexing, reference resolution, and research
audits.

It does not parse complete TeX projects, expand document-defined macros, extract
typed statements or mentions from source trees, resolve reference targets, or
reconcile extracted records. Those workflows live in `doc_processing.tex_source`,
`doc_processing.references`, `doc_processing.reconciliation`, and their consumers.

## Structure

- `syntax/text.py`: offset-preserving comment masking plus lossy cleanup of
  comments, citations, references, delimiters, formatting commands, operators,
  and supported semantic command tokens.
- `syntax/rendered.py`: the shared Unicode-to-token translation used to compare
  rendered text with LaTeX spellings.
- `statements/types.py` and `statement_types.json`: the canonical statement-type
  vocabulary, aliases, environment names, and matching configuration.
- `statements/normalization.py`: statement body keys that remove source-only
  syntax while retaining lossy-command and unknown-command evidence needed for
  safe exact comparisons.
- `references/`: command patterns, distinct source/prose identity keys, parsing,
  grouped expansion, classification policy, and semantic enrichment. See
  `references/README.md` for its detailed contracts.

The package `__init__.py` files intentionally provide no aggregate exports. Import
the concrete module that owns the required interpretation.

## How it works

```text
isolated LaTeX source or rendered text
    -> syntax masking or comparison-oriented cleanup
    -> statement branch: vocabulary lookup + evidence-carrying body key
       reference branch: command recognition + purpose-specific normalization
                         + optional parsing, expansion, or enrichment
    -> extraction, matching, indexing, reconciliation, or resolution consumer
```

These stages accept already isolated strings or dictionary-shaped reference
payloads. Source scanners and higher-level domain objects remain responsible for
establishing context before calling them.

## Usage

Use `mask_latex_comments()` when source offsets must remain stable and
`strip_latex_comments()` or `normalize_latex_text()` only when a lossy projection
is appropriate. Callers that need visible mathematical tokens should explicitly
select `SEMANTIC_LATEX_COMMAND_TOKEN_MAP` rather than assuming arbitrary commands
carry known meaning.

Use `analyze_statement_text()` when exact-safety evidence matters;
`normalize_statement_text()` returns only its comparison text. Statement type
consumers should reuse the exported vocabulary and alias constants instead of
maintaining local environment lists. For labels, citations, and references, use
the purpose-specific interfaces described in `references/README.md`.

## Key invariants

- Normalized text is a deterministic comparison key, not source identity and not
  a reversible or mathematically complete rendering of LaTeX.
- Comment masking replaces only unescaped comment content with spaces and preserves
  every source offset; stripping is allowed to change layout.
- Rendered-character replacements express matching equivalence, not mathematical
  identity. Layout and matching code share the same translation table so their
  projections cannot drift independently.
- Statement type names, environment aliases, and edit-distance settings come from
  the versioned JSON vocabulary. Canonical names and reverse maps are derived from
  that one source at import time.
- A `StatementBodyKey` may erase known syntax but records canonical lossy-command
  families and unknown commands. Its `exact_key` is unavailable when unknown
  commands were discarded or the normalized body is empty.
- Source-label identity and human-visible locator comparison are different
  domains. Reference utilities must not substitute lossy prose normalization for
  an authoritative TeX/AUX key.
- Recognition is conservative and regex-based; unsupported macros or ambiguous
  syntax remain unknown instead of being assigned invented semantics.
