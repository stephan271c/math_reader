# Research Pipeline Analysis

This is the offline precision/recall evaluation stage for the research pipeline.
It measures statement extraction and reference resolution against
`processed_data/` and `processed_output/`. It does not ingest papers or run LLM
inference, and running it does not change a production matching or resolution
policy.

Stage 6 is a collection of focused evaluation entry points rather than a single
ordered job. Production matching, reconciliation, and reference resolution live
under `doc_processing.matching`, `doc_processing.reconciliation`,
`doc_processing.references`, and stage `s05_postprocess`; evaluation code here
scores those implementations while keeping evaluation artifacts separate.

## Structure

- `statement_verifier/`: the main gold-versus-LLM statement verification package,
  including its CLI, modern production-alignment adapter, historical matcher,
  reference analysis, and report contracts. See its README for mode-specific
  behavior.
- `run_verify_gold_set.py`: thin CLI shim that delegates to
  `statement_verifier.cli.main`.
- `evaluate_union_reference_verifier.py`: gold-facing reference precision/recall
  (structured + programmatic references); no LLM calls.
- `aggregate_reference_verifier_reports.py`: aggregates the reference
  precision/recall numbers produced by the verifier.
- `confusion_metrics.py`: small shared confusion-matrix utility used by the
  reference evaluators.

## How it works

1. An evaluator loads a bounded corpus from `data/`, `processed_data/`,
   `processed_output/`, or caller-supplied fixtures and review labels.
2. Input adapters validate identities and normalize artifacts into verifier or
   reference-audit contracts.
3. Scorers produce coverage ledgers, confusion counts, and disagreements.
   Commands normally write these products under the gitignored `reports/` tree
   or an explicitly supplied output directory.

## Usage

Run modules from `backend` with the project virtual environment active. The
primary end-to-end verifier entry point is:

```bash
python -m doc_processing.research_pipeline.s06_analysis.statement_verifier \
  --paper-id <paper-id> --data-dir <data-root> \
  --processed-dir <processed-root> [--model <model>]
```

`run_verify_gold_set.py` is the convenience entrypoint for the verifier CLI.
`__init__.py` does not define a convenience API, so programmatic callers import
the specific typed contract, loader, evaluator, or scorer they need.

Upstream inputs come from `s02_tex_extract`, `s04_llm_inference`, and
`s05_postprocess`. Outputs are evaluation evidence, not a runtime pipeline stage.
Default external workspace paths are defined by `../workspace.py`.

## Key invariants

- Keep current production behavior explicitly identified; assignments and metrics
  are not interchangeable without a shared scorer and candidate universe.
- Preserve stable paper, statement, candidate, case, policy, schema, and corpus
  identities. Review labels and hashes are part of the evidence contract, not
  disposable run output.
- Full row-level reports belong in ignored `reports/` storage or CI artifacts;
  commit only durable labels, compact summaries, and small regression fixtures
  according to `docs/research_pipeline/research_artifact_policy.md`.
- Evaluation is non-mutating. Running a report does not promote configuration
  into production. Promotion requires an explicit code/configuration change
  outside this directory.
