# Backend Scripts

This directory contains repository-local test launchers and grouped command-line
tools. The Python modules reuse application contracts but are not an alternate
runtime service layer, and the production image does not include this directory.

Production ingestion, indexing, and retrieval remain under `app` and
`doc_processing`. The file-backed mathematical-statement workflow lives in the
sibling `research_pipeline` package. Investigation procedures and interpretation
belong with their evaluation artifacts and reports rather than in runtime code.

## Structure

- The root shell scripts are stable repository infrastructure.
  `run-tests-bounded.sh` selects a pytest tier and applies time, memory, worker,
  network, and PostgreSQL guards; `run-tests-raw.sh` is the unbounded debugger;
  `run-playwright-full-stack-server.sh` starts the backend used by the production
  browser-test configuration.
- `maintenance/` contains explicit database and artifact repair commands.
  `backfill_document_metadata.py` admits bounded metadata regeneration work, while
  `recover_legacy_document.py` replays one pre-compact OCR/LLM checkpoint set and
  only writes current-schema data when given `--apply`.
- `external_sources/` contains local nLab, Stacks, and Wikipedia synchronization,
  sampling, chunk comparison, and retrieval-evaluation commands. Its fixed title
  manifest travels with the Wikipedia sample command.
- `retrieval_evaluation/` contains the sampled lexical/vector/hybrid RAG study:
  sample preparation, embedding cache, BM25 challengers, blinded judgment
  preparation and consolidation, and locked result rescoring. Its `archive/`
  directory retains the original focused FTS evaluator as non-runnable research
  provenance.
- `benchmarks/alignment_performance/` contains bounded synthetic performance
  harnesses for alignment, fuzzy matching, block preparation, statement search,
  and selection expansion.

The compiler-guided TeX gold replay belongs to the offline research workflow and
therefore lives at `research_pipeline.s06_analysis.compiler_guided_tex_gold_replay`.

Focused coverage lives in `tests/scripts/test_evaluate_sampled_rag_fts.py`;
test-runner policy is in `tests/TESTING_GUIDELINES.md`.

## How it works

The large retrieval study follows an artifact pipeline:

```text
deterministic paper manifest
  -> chunks exported with the application planner
  -> blinded source-authored questions
  -> locked vector/lexical/hybrid rankings + candidate pool
  -> blinded relevance grading and adjudication
  -> judgment-only rescoring and paired comparisons
```

The evaluator uses application normalization and chunk planning, stores model
embeddings in the local SQLite cache, and loads a temporary PostgreSQL table for
the compared ranking engines. Results record model, chunker, database, source,
and cache provenance. Rescoring hashes its locked inputs so later metric changes
remain tied to the exact rankings and judgments used.

The test runners activate `backend/.venv`, invoke `uv run --no-sync pytest`, and
select a marker lane. The bounded runner adds the available aggregate timeout
and memory scope or verifies the declared CI memory boundary.

## Usage

Run commands from `backend` so project imports resolve consistently:

```bash
source .venv/bin/activate
uv run python -m scripts.retrieval_evaluation.evaluate_sampled_rag_fts --help
uv run python -m scripts.external_sources.sync_external_source_corpora --help
uv run python -m scripts.maintenance.backfill_document_metadata --help
bash scripts/run-tests-bounded.sh fast
```

Each maintained executable module's `main()` and argparse subcommands are its
CLI interface. Prefer the commands in the relevant tuning document for a real
evaluation run because the input artifact versions, PostgreSQL extensions,
model settings, and output locations are part of the experiment. Archived
modules are provenance, not supported commands. Internal ranking, cache, and
JSON helpers are shared implementation details.

Legacy document recovery defaults to a dry run and requires an isolated staging
database restored from the old dump. Its target preflight accepts only the
uploaded-only post-squash record with an identical source-PDF hash; `--apply`
rechecks that fence under a row lock and publishes OCR, rebuilt alignment, and
the safe statement subset in one transaction. The JSON artifacts retain every
saved LLM row, including rows the compact schema cannot represent because they
lack canonical OCR offsets.

## Key invariants

- The bounded test runner never selects PostgreSQL or network tests implicitly;
  those lanes require their explicit environment opt-ins. PostgreSQL remains
  serial, and worker count is limited to one through four.
- Evaluation chunking and query normalization reuse application contracts;
  changing their configuration changes the experiment and must be reflected in
  recorded provenance and regenerated artifacts.
- Embedding cache keys include text, model fingerprint, library/backend
  versions, prompt, precision, normalization, and dimensional settings. Cached
  and newly computed vectors must have one finite, common dimension.
- Sample and authoring preparation is deterministic for the supplied seed and
  validates balanced coverage, unique IDs, valid chunk references, and at least
  one answer-bearing authored chunk per case.
- Candidate grading is blinded to retrieval-system identity. Already known
  judgments are excluded, shard coverage must be exact, and unresolved
  answer-bearing threshold disputes prevent final consolidation.
- `evaluate_sampled_rag_fts.py` uses a temporary table dropped with its database
  transaction; its durable side effects are the requested JSON artifacts and
  embedding-cache entries. The historical focused evaluator was designed to read
  persisted chunks without mutating them.
- `rescore_sampled_rag_fts.py` never reruns retrieval; it recomputes metrics from
  locked ranking rows and records hashes of the inputs it consumed.
