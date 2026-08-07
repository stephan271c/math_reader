# LaTeX Reference Utilities

This package provides reusable vocabulary, normalization, parsing, expansion,
and policy helpers for references found in LaTeX-derived text. It is shared by
TeX extraction, reference resolution and reconciliation, statement indexing,
and research/audit workflows.

The package does not scan complete source trees, construct typed TeX mentions,
resolve a mention to a statement, or project resolved edges. Those operations
belong to `doc_processing.tex_source`, `doc_processing.references`, and
`doc_processing.reconciliation`.

## Structure

- `commands.py`: common regular expressions for `\label`, `\bibitem`, reference,
  and citation commands.
- `normalization.py`: canonical statement-type and visible-locator keys, plus the
  exact `SourceLabelKey` contract used for authoritative TeX/AUX labels.
- `parsing.py`: best-effort primitives for prose statement names, equation
  locators, bracket or command citations, sub-locators, and assumptions.
- `labels.py`: typed-label suffix parsing and conservative classification of
  figure, table, section, and list labels as non-mathematical.
- `expansion.py`: ordered, bounded expansion of safely recognized grouped
  statement or equation references.
- `semantics.py`: citation/equation enrichment and independent bracket-citation
  variants for dictionary-shaped reference payloads.
- `policy.py`: immutable switches controlling low-confidence mention admission;
  the `gold` profile is conservative and `legacy` preserves broader behavior.

The package-level `__init__.py` does not re-export an aggregate API. Callers
import the concrete module that owns the relevant contract.

## How it works

```text
raw command argument or rendered reference prose
    -> syntax recognition in commands/parsing
    -> purpose-specific type and locator normalization
    -> optional grouped-reference expansion and semantic enrichment
    -> TeX mention extraction or downstream reference resolution
```

`ReferencePolicy` is consumed by the source-aware mention extractor to decide
which textual and bracket forms may become mentions. Once references are in
payload form, `doc_processing.references.traversal` materializes fresh variants,
expands safe groups, and applies semantic classification before resolution.

## Usage

Use `normalize_source_label_key()` for keys captured from `\label`, `\ref`, or
AUX data. Use `VisibleStatementNameKey` and the canonical/verbatim prose
normalizers for human-visible statement locators. These are intentionally
different identity domains.

Use the functions in `parsing.py` for an already-isolated text fragment. Empty
results mean the supported syntax was not recognized; they do not prove that no
reference exists. Use `build_reference_policy()` at extraction/configuration
boundaries rather than reproducing profile defaults in callers.

## Key invariants

- Authoritative source-label keys preserve their complete argument content,
  including case, whitespace, punctuation, delimiters, and subitems.
- Prose normalization is comparison-oriented and may lowercase, remove
  whitespace or balanced delimiters, and expose explicitly ordered relaxed
  locator variants. It must not be substituted for source identity.
- Parsing is regex-based and deliberately conservative; it is not a general TeX
  parser or macro expander. Ambiguous parentheticals and unsupported forms are
  left unclassified.
- Numeric citation identifiers must not be mistaken for statement numbers.
  Equation labels are admitted only when surrounding syntax supplies equation
  evidence.
- Group expansion preserves source payload fields, marks derived records, keeps
  encounter order, deduplicates locators, and bounds numeric range expansion.
- Non-math label context takes precedence over prefix heuristics, and prefix
  matches require a boundary to avoid incidental word prefixes.
- Semantic enrichment may mutate the supplied reference copy with derived
  fields, but it never resolves that reference to a target.
