# Research Pipeline Analysis

This is the offline verification and evaluation stage for the research pipeline.
It consumes gold statements, LLM parts, resolved references, reviewed labels,
and saved reports to measure extraction, linking, reconciliation, and repair.
It does not ingest papers or run LLM inference, and an experiment here does not
by itself change a production matching or resolution policy.

Stage 6 is a collection of focused research entry points rather than a single
ordered job. Production matching, reconciliation, and reference resolution live
under `doc_processing.matching`, `doc_processing.reconciliation`,
`doc_processing.references`, and stage `s05_postprocess`; analysis code may call
or replay those implementations while keeping evaluation artifacts separate.

## Structure

- `statement_verifier/`: the main gold-versus-LLM verification package, including
  its CLI, modern production-alignment adapter, historical matcher, reference
  analysis, and report contracts. See its README for mode-specific behavior.
- `evaluate_*.py` and `exact_target_scoring.py`: neutral scoring and comparison
  tools for saved checkpoints, named policies, statement boundaries, reference
  pipelines, and reconciliation corpora.
- `sweep_*.py`, `build_*_review_queue.py`, and
  `build_statement_balanced_eval_set.py`: parameter studies and deterministic
  human-review corpus builders. `review_sweep_contracts.py` and
  `confusion_metrics.py` hold small shared contracts for these workflows.
- `evaluate_statement_checkpoint_comparison.py`,
  `evaluate_statement_profile_comparison.py`,
  `analyze_statement_fallback_counterfactual.py`, and
  `statement_alignment_replay.py`: checkpoint comparison, in-memory policy
  comparison, analysis-only fallback scoring, and deterministic replay of the
  selected statement assignment algorithm.
- `analyze_*.py`, `audit_numeric_reference_targets.py`,
  `equation_resolution_audit.py`, `statement_location_audit.py`, and
  `absolute_reference_audit.py`: targeted diagnostics and caller-supplied audit
  contracts for statements, locations, equations, and references.
- `research_report_manifest.py` and `refactor_benchmark_inventory.py`: provenance
  and inventory tooling for reproducible report families.
- `sweep_scripts.md`, `STATEMENT_ALIGNMENT_BENCHMARK.md`, and
  `statement_alignment_dp_experiment.md`: sweep maintenance, benchmark
  interpretation, and the retained dynamic-programming experiment record.

## How it works

1. A command or programmatic evaluator loads a bounded corpus from `data/`,
   `processed_data/`, `processed_output/`, explicit checkpoint trees, or
   caller-supplied fixtures and review labels.
2. Input adapters validate identities and normalize artifacts into verifier,
   reference-audit, or production reconciliation contracts.
3. The selected current, historical, or counterfactual policy is run against a
   fixed candidate universe; comparison drivers keep saved baselines distinct
   from policies executed in memory.
4. Scorers produce coverage ledgers, confusion counts, disagreements, review
   queues, and provenance hashes. Commands normally write these products under
   the gitignored `reports/` tree or an explicitly supplied output directory.

## Usage

Run modules from `backend` with the project virtual environment active. The
primary end-to-end verifier entry point is:

```bash
python -m doc_processing.research_pipeline.s06_analysis.statement_verifier \
  --paper-id <paper-id> --data-dir <data-root> \
  --processed-dir <processed-root> [--model <model>]
```

Most executable files expose their own `python -m ... --help` interface. Use the
named evaluation or sweep module directly when reproducing that report family;
use the verifier package for routine gold-set verification. `__init__.py` does
not define a convenience API, so programmatic callers import the specific typed
contract, loader, evaluator, or scorer they need.

Upstream inputs come from `s02_tex_extract`, `s04_llm_inference`, and
`s05_postprocess`. Outputs are research evidence and review inputs, not a runtime
pipeline stage. Default external workspace paths are defined by `../workspace.py`.

## Key invariants

- Keep current production behavior, frozen checkpoint behavior, and historical
  research matchers explicitly identified; their assignments and metrics are not
  interchangeable without a shared scorer and candidate universe.
- Preserve stable paper, statement, candidate, case, policy, schema, and corpus
  identities. Review labels and hashes are part of the evidence contract, not
  disposable run output.
- Full row-level reports belong in ignored `reports/` storage or CI artifacts;
  commit only durable labels, compact summaries, manifests, and small regression
  fixtures according to `docs/research_pipeline/research_artifact_policy.md`.
- Analysis is normally non-mutating. `audit_numeric_reference_targets.py` is an
  explicit exception: repairs require selected repair flags plus either
  `--in-place` or a separate `--repair-output-dir`.
- A policy sweep or counterfactual report does not promote configuration into
  production. Promotion requires an explicit code/configuration change outside
  this directory and evidence appropriate to that policy's contract.
