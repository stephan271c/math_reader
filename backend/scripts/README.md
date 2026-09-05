# Backend Scripts

This directory contains test runners and command-line research tools for
evaluating lexical, semantic, and hybrid RAG retrieval. They reuse application
contracts but produce offline artifacts rather than serving requests.

Study procedures and interpretation live in `docs/tuning`. Production ingestion,
indexing, and retrieval remain under `app` and `doc_processing`; this directory
is not an alternate runtime service layer.

## Structure

- `backfill_document_metadata.py` inspects or enqueues a bounded page of first-chunk
  document search metadata from persisted OCR. See
  [document search metadata](../docs/document-search-metadata.md) for dry-run,
  captured-configuration admission, pagination, and regeneration usage.

- `run-tests-bounded.sh` selects a pytest tier and applies time, memory, worker,
  network, and PostgreSQL guards. `run-tests-raw.sh` is the unbounded debugger.
- `evaluate_rag_fts.py` preserves the original focused one-document evaluator
  used by the historical PostgreSQL FTS study. Its embedding import predates the
  current process-owned runtime, so it is research provenance rather than a
  maintained command-line workflow.
- `evaluate_sampled_rag_fts.py` chunks sampled paper workspaces with the
  application planner, embeds passages and queries, ranks document and corpus
  scopes in a temporary PostgreSQL table, and writes multi-paper results plus a
  blinded candidate pool.
- `eval_embedding_cache.py` provides its device-independent float32 SQLite
  cache; `sampled_rag_bm25.py` supplies the optional `pg_textsearch` challengers.
- `recover_legacy_document.py` replays one pre-compact OCR/LLM checkpoint set
  without provider calls, exports the full recovery evidence, and can atomically
  publish only current-schema canonical statement spans with `--apply`.
- `prepare_large_sampled_rag_eval.py` expands the paper sample;
  `prepare_large_question_authoring.py` prepares and validates blinded cases.
- `prepare_sampled_judgment_delta.py` removes already judged/authored candidates
  and balances the remaining blinded grading work across shards.
- `consolidate_sampled_bm25_judgments.py` measures agreement and adjudicates
  disputes; `rescore_sampled_rag_fts.py` applies grades to locked rankings.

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
uv run python -m scripts.evaluate_sampled_rag_fts --help
bash scripts/run-tests-bounded.sh fast
```

Each maintained executable module's `main()` and argparse subcommands are its
CLI interface. Prefer the commands in the relevant tuning document for a real
evaluation run because the input artifact versions, PostgreSQL extensions,
model settings, and output locations are part of the experiment. The focused
legacy evaluator is retained only to document the earlier study. Internal
ranking, cache, and JSON helpers are shared implementation details.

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
