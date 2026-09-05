# Programmatic Reference Audit

This package independently re-extracts references from resolved statement text and
compares them with the resolver's structured references. It is diagnostic
post-processing: it records agreement, mismatches, and review candidates, but it
does not choose targets or change reference resolution.

The production post-processing facade in `../resolve_statement_references.py`
attaches the frozen legacy audit after shared resolution completes. The V1
named-relation policy is also exposed for research evaluation, where occurrence
provenance and conservative, non-consuming suggestions are required.

## Structure

- `audit.py`: orchestration and primary entry points for statement-level audits,
  attachment to resolved statements, and aggregate legacy totals.
- `semantic_extraction.py`: conservative extraction from `statement` and `proof`
  text, including citation-backed semantic locators and self-reference filtering.
- `comparable_entries.py`: payload validation and projection of structured and
  programmatic references into canonical statement, equation, or semantic
  identities. It also preserves source order for V1 relation entries.
- `locator_matching.py`: the frozen legacy policy for exact consumption,
  wrong-type pairing, fuzzy locator scoring, ordered matching, and ambiguity
  reporting.
- `locator_relations.py`: the V1 named-relation policy. It confirms only exact or
  uniquely pairable same-locator/wrong-type occurrences and emits other relations
  as review evidence.
- `audit_config.py`: policy identifiers, schema and normalization identifiers,
  and immutable configuration for both policies.

## How it works

1. Validate each structured resolver reference and project comparable references
   to normalized identities; explicitly non-comparable resolution states remain
   valid inputs but produce no comparison entry.
2. Extract references independently from statement and proof text, enrich them
   with shared LaTeX reference semantics, remove references to the statement's
   own labels or equations, and project the remainder to the same identities.
3. Compare the two entry sets under the selected policy.
4. Return extracted references plus an audit payload. The legacy attachment path
   writes `programmatic_references` and `reference_audit` onto each statement and
   folds its counts into the resolver summary.

```text
resolved structured refs ─┐
                          ├─ canonical entries ─ policy ─ audit payload
statement/proof text ─ extraction ──────────────┘
```

## Usage

Use `audit_references_for_statement()` for an isolated legacy comparison, or
`attach_reference_audits_to_statements()` for the mutating production attachment
path. `build_reference_audit_attachment()` builds the same two statement fields
without applying them.

For occurrence-preserving research output, use
`audit_references_for_statement_v1()` with a non-negative `statement_position`.
Call `audit_comparable_reference_entries()` or its V1 counterpart only when the
caller already owns correctly projected entries. Analysis jobs also import the
configuration and projection helpers directly when sweeping or evaluating audit
policies.

The subsystem depends on the shared reference parser, normalizer, expansion, and
identity model under `doc_processing.latex_utils` and `doc_processing.references`.
`rapidfuzz` supplies similarity evidence; the shared resolver remains upstream
and is intentionally not invoked here.

## Key invariants

- Comparison identities are category-specific: statement type plus locator,
  equation locator, or semantic locator plus citation context. Grouped references
  expand to atomic identities before comparison.
- Structured inputs must carry a valid identity or an explicit accepted
  non-comparable state such as unlinked, out-of-scope, citation, analysis failure,
  or a linked reference object; malformed payloads fail validation.
- Legacy matching consumes exact identities first, then same-locator/wrong-type
  pairs, and only then considers partition-compatible fuzzy locator candidates.
- V1 preserves duplicate mentions and source order. Non-exact named relations are
  suggestions only: both occurrences remain in the one-sided output.
- `attach_reference_audits_to_statements()` mutates its statement dictionaries;
  audit results never feed back into link selection or equation bounding boxes.
