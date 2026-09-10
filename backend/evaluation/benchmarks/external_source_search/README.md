# External-source search benchmark

`judged_queries.json` is evaluation data for the mutable, synchronized nLab,
Stacks Project, and Wikipedia corpora. Its titles, tags, and article identities
are intentionally real so retrieval measurements represent production-like
corpus behavior. It is not a pytest fixture and must not be used by unit or
component tests.

From `backend/`, activate `.venv` and run
`uv run python -m scripts.external_sources.evaluate_external_source_search` only after synchronizing
the selected corpora. Record the upstream corpus revisions with any published
result so changes in mutable source data are distinguishable from retrieval-code
changes.

Tests of the judgment loader use the separate, synthetic fixture at
`backend/tests/fixtures/external_source_search/synthetic_judged_queries.json`.
