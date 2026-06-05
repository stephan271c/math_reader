# Sweep Scripts

The sweep scripts in this directory were written as one-off research and
calibration tools. Some duplication is acceptable here: keeping a script
self-contained can make it easier to rerun, audit, and modify for a single
experiment.

The notes below are not a mandate to abstract everything. They describe the
places where the current duplication can become costly if these scripts keep
being reused as operational tooling.

## Current Friction

### Repeated run scaffolding

Several scripts repeat the same small utilities:

- run ID generation
- CSV writing
- comma-separated float parsing
- metric formatting
- markdown summary table rendering
- review label synchronization

This is not inherently a problem for one-off scripts. It becomes a problem when
bug fixes or output format changes need to be applied consistently across
statement sweeps, reference sweeps, and full-grid sweeps.

### Repeated profile-grid evaluation

The statement and reference sweeps each build parameter grids, initialize
process-pool worker globals, evaluate profiles, collect rows, and choose a
recommended configuration. The details differ, but the orchestration shape is
similar.

This duplication is tolerable while the scripts are experimental. If new sweeps
keep being added, a small shared helper for profile execution could reduce the
chance that concurrency, progress reporting, or error behavior drifts between
scripts.

### Hard-coded prior run paths

Some scripts embed paths to earlier review label outputs. That is useful for
reproducibility, but it also couples future runs to local historical artifacts.

Prefer making these paths explicit CLI inputs when the script is expected to be
run outside the original experiment context.

### Private helper imports

Some sweep scripts import underscored helpers from production modules, especially
reference-audit internals. That is a signal that the sweep needs reusable
matching primitives that are not currently exposed as a stable API.

This is acceptable for exploratory analysis, but if those helpers are now part
of the calibration workflow, they should be promoted to a small public module
with names that describe the intended contract.

### Output schema drift

Review queues, label CSVs, summary CSVs, and markdown summaries are assembled in
multiple places. Repeated field lists make it easy for one script to add a
column while another silently omits it.

If reviewers are consuming these outputs repeatedly, shared field definitions or
one CSV-writing helper would be a practical improvement.

## Suggested Refactor Threshold

Do not refactor solely because two scripts look similar. Consider extracting a
shared helper only when one of these is true:

- the same bug has to be fixed in more than one sweep script
- the same output schema is consumed by more than one review workflow
- a new sweep script would copy more than a page of orchestration code
- a private production helper is imported by more than one analysis script
- a script has moved from one-off analysis to a regularly rerun benchmark

## Low-Risk Improvements

The safest first extractions would be:

- `sweep_io.py` for run IDs, CSV writing, float parsing, and metric formatting
- `review_labels.py` for preserving existing labels and creating blank label rows
- public reference-matching helpers for the functions currently imported from
  `doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.audit`
  with leading underscores

Keep the parameter-grid logic script-local until it is clear that the same grid
runner is needed by multiple active workflows.
