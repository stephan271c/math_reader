# TeX Reference Linking

This package resolves normalized reference mentions from statements and proofs
against canonical targets discovered in a TeX source graph. It is the semantic
linking boundary between source parsing and the public `TexReferenceMention` /
`TexReferenceTarget` graph emitted by TeX extraction.

Mention recognition, source-span recovery, statement and equation parsing, and
bibliography discovery happen in the neighboring `latex_utils` and
`latex_parser` packages. This package does not parse arbitrary TeX, choose a
document root, perform fuzzy matching, or persist extraction results.

## Structure

- `mention_contracts.py` defines the parser-local `ReferenceMention` fact used
  for command references, typed textual references, equation locators, and
  citations.
- `target_index.py` builds normalized lookups over statement targets and
  statement-owned equations, then enriches them with canonical equation,
  label, non-math, bibliography, and AUX-derived targets.
- `mention_resolver.py` applies lookup precedence and
  `ReferenceResolutionPolicy` to one mention at a time.
- `contracts.py` defines the validated `ReferenceResolutionResult`, including
  candidate evidence for linked, unlinked, and out-of-scope cases. Ambiguity is
  an unlinked internal result with reason `ambiguous` and multiple candidates.

The package `__init__.py` deliberately provides no broad re-export. Focused
callers import the concrete module that owns the required contract or operation.

## How it works

The parent extraction pipeline uses the subsystem in four stages:

1. Parser facts for every extracted statement are converted into statement and
   statement-local equation targets. AUX label-number data enriches their typed
   and equation-number lookups.
2. `latex_parser.reference_linking.build_tex_reference_target_index()` adds
   canonical parser targets and non-math scope evidence without reconstructing
   their source fields.
3. `resolve_reference_mention()` normalizes a mention and searches the prepared
   index. Command references prefer statement and equation targets; typed prose
   prefers type-plus-number before label suffixes; citation references prefer
   source bibliography evidence before AUX evidence.
4. `extraction.py` chooses the concrete source occurrence of a linked semantic
   target, projects the mention span, and publishes the canonical extraction
   contracts. An ambiguous internal result is published as an `ambiguous`
   mention with no target ID.

Resolution is intentionally abstention-first. A candidate links only when it is
unique after the applicable semantic deduplication; competing candidates remain
visible as ambiguity rather than being selected by document order.

## Usage

Application code should normally call `prepare_tex_directory()`,
`finalize_tex_analysis()`, or `extract_tex_directory()` from the parent
`extraction` module. Those entry points supply consistent parser facts, policy,
source coordinates, and optional AUX compilation data.

For focused parser work, build a `ReferenceTargetIndex` with
`build_statement_reference_target_index_from_facts()`, enrich it once with
`enrich_tex_reference_target_index()`, then pass parser-produced
`ReferenceMention` values to `resolve_reference_mention()`. The convenience
`build_statement_reference_target_index()` is suitable only when the public
statement fields contain all required reference facts.

Tests for these contracts live in
`tests/doc_processing/research_pipeline/test_reference_contracts.py`,
`test_reference_target_index.py`, and `test_reference_resolution.py`; extraction
integration cases exercise the parent `extract_tex_directory()` entry point.

## Key invariants

- `StatementReferenceFacts` are keyed by statement index: every statement must
  have exactly one fact record, while reordered records remain valid.
- Labels, types, and equation numbers are normalized only for lookup. Canonical
  target objects and source spelling remain the payload authority.
- A linked result has exactly one selected target and includes it among its
  candidates. Non-linked results cannot carry a selected target, and candidate
  counts must match the recorded candidates.
- Non-math labels are `out_of_scope` under the default math-only policy. They
  become eligible only when policy explicitly permits them.
- Missing command targets report `compile_unavailable` when AUX compilation was
  unavailable; a missing target is not treated as evidence that no label exists.
- AUX-only `\eqref` targets are installed lazily and deduplicated by stable target
  ID, so the index is not immutable after construction.
- When one semantic target has several source occurrences, selection prefers an
  exact file/occurrence match, then the nearest preceding document occurrence,
  then the first positioned occurrence. Ambiguity is resolved before this step.
