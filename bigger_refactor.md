# Reference Resolution Refactor Tracker

## Completed So Far

Reference-resolution summary serialization is centralized in
`doc_processing/references/summary.py`. `resolve_directory(...)` and the
extraction pipeline share the same helper for rates, `analysis_by_kind`,
equation counters, audit counters, sorted method counters, and caller-specific
metadata.

Raw statistics collection has also been moved behind
`doc_processing/references/stats.py::ResolutionStats`. Resolver and equation
helpers now record semantic events on the collector instead of directly
mutating loose aggregate stat field names. `resolve_references(...)` still
returns the same raw dictionary shape via `stats.as_raw_dict()`, so public
callers and final summary output remain unchanged.

Reference traversal and materialization now live in
`doc_processing/references/traversal.py`. `_resolve_statement_references(...)`
consumes classified materialized records with a `kind_key`, while resolver keeps
kind-specific resolution, stats recording, unresolved-reference collection, audit
attachment, and updated-reference assembly. Focused traversal tests cover grouped
absolute ordering, semantic multi-citation materialization, unknown-kind
normalization, and copy semantics.

Absolute reference resolution has been split out into
`doc_processing/references/absolute.py`. Candidate scoring, candidate choice,
absolute primary resolution, resolved-index normalization, assumption
multi-label primary selection, and equation-link coordination for absolute
references now live there. `resolver.py` still records absolute stats and
unresolved-reference records, but delegates absolute payload mutation to
`resolve_single_absolute_reference(...)`.

Shared resolution state now lives in `doc_processing/references/context.py`.
`resolver.py` imports and re-exports `ResolutionContext` for compatibility with
possible external imports, while internal imports now point at the shared context
module.

## Current Shape

The reference-resolution package now has clearer responsibility boundaries:

- `traversal.py` owns reference variant expansion, grouped-reference expansion,
  classification enrichment, payload copying, and `kind_key` normalization.
- `absolute.py` owns absolute-reference candidate scoring, primary resolution,
  resolved-index normalization, and equation-link coordination.
- `context.py` owns the shared `ResolutionContext` dataclass.
- `resolver.py` owns kind routing, semantic/non-absolute resolution, stats
  recording, unresolved-reference records, audit attachment, reverse `used_by`
  links, directory loading, and summary construction.
- `equations.py` owns equation bbox lookup, anchor matching, equation fallback
  resolution, and `equation_link` payload construction.
- `stats.py` owns raw counter defaults, analysis-by-kind defaults, audit-counter
  folding, method counters, and equation/reference counter increments.
- `summary.py` owns final summary serialization and rate calculation.

This is a better baseline. The largest resolver extraction is complete, and the
remaining work is mostly about tightening the smaller orchestration seams without
changing public APIs or JSON output.

## Next Refactor Opportunities

### 1. Centralize Resolution Metadata Helpers

`absolute.py` and `resolver.py` both still contain a local
`_set_resolution_metadata(...)` helper. This duplication is small, but it is now
the most obvious remaining overlap between absolute and semantic/non-absolute
resolution.

Suggested next step: move the shared metadata mutation helper into a tiny
internal module such as `doc_processing/references/payloads.py`, or rename and
export it from a focused internal helper module. Keep the helper dictionary-based
and preserve existing field-removal behavior for empty `candidate_resolutions`
and `sub_locator`.

### 2. Define Narrow Internal Types for Remaining Resolver Results

Most helpers still pass mutable `dict[str, Any]` reference payloads directly.
That is appropriate at the API boundary, but internal decision results can be
made more explicit.

Candidate targets:

- a type alias or small dataclass for unresolved-reference records
- a small dataclass for semantic/non-absolute resolution decisions if semantic
  behavior grows beyond the current deferred-locator metadata assignment

Keep unchanged:

- stored reference dictionaries
- output JSON field names
- public return values

Avoid converting the full reference payload to a dataclass in one pass. The
payload is still externally shaped JSON, so typed internal result objects should
wrap decisions rather than replace payload dictionaries.

### 3. Consider a Semantic Resolution Module

`resolver.py` still owns `_resolve_semantic_reference(...)` and
`_resolve_non_absolute_reference(...)`. That is acceptable today because the
logic is small, but if semantic citation resolution gains real target matching,
move semantic handling into `doc_processing/references/semantic.py` before it
grows inside the resolver orchestration loop.

Keep unchanged:

- `semantic_locator_unavailable` and `semantic_locator_deferred` method strings
- confidence behavior for semantic citation items
- analysis status behavior for citation references
- non-absolute fallback method/confidence defaults

### 4. Optional Public/Internal Import Cleanup

`ResolutionContext` now lives in `context.py`, but `resolver.py` re-exports it
for compatibility with possible external imports. Internal call sites now import
from `doc_processing.references.context` directly.

Do not remove the resolver import surface unless there is no external dependency
on that symbol.

## Tests To Run For Future Refactors

From `backend/`:

```bash
source .venv/bin/activate
uv run pytest tests/doc_processing/references/test_stats.py
uv run pytest tests/doc_processing/references/test_summary.py
uv run pytest tests/doc_processing/references/test_traversal.py
uv run pytest tests/doc_processing/research_pipeline/test_reference_resolution_equations.py
uv run pytest tests/doc_processing/research_pipeline/test_resolve_references.py
uv run pytest tests/doc_processing/research_pipeline/test_reference_resolution_audit.py
uv run pytest tests/doc_processing/research_pipeline/test_reference_resolution_grouped_mentions.py
uv run pytest tests/doc_processing/extraction/test_statement_pipeline.py
uv run ruff check doc_processing/references tests/doc_processing/references tests/doc_processing/research_pipeline/test_reference_resolution_equations.py tests/doc_processing/research_pipeline/test_reference_resolution_grouped_mentions.py tests/doc_processing/research_pipeline/test_reference_resolution_classification.py
```

Current focused refactor baseline after the absolute extraction:

- pytest command above: 94 passed
- ruff command above: all checks passed

## Standing Acceptance Criteria

- Public APIs like `resolve_references(...)` and `resolve_directory(...)` remain
  unchanged unless a separate migration is planned.
- Final summary keys and value shapes remain unchanged.
- Equation resolution, bbox matching, audit algorithms, and `equation_link`
  objects remain behaviorally unchanged.
- Method strings, confidence strings, and source strings stay stable.
- Final summary output continues to come from
  `build_reference_resolution_summary(...)`.
- New internal modules should reduce responsibility overlap without introducing
  broad rewrites or unrelated cleanup.
