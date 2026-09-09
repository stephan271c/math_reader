# Statement Verifier

This package compares gold statements from `statements.json` with statements
extracted into `llm_output` part files and writes per-paper verification
reports. It is an analysis and validation layer: statement extraction, LLM
generation, canonical production linking, and reference resolution are owned by
other packages.

The default modern path replays the pinned production statement-alignment core
and adds research-facing classifications and reports. A separate historical
path preserves the older threshold-based matcher for explicit legacy runs and
controlled comparisons; its tuning options do not apply to modern verification.

## Structure

- `cli.py`, `__main__.py`, and `engine.py`: command-line entry points and the
  per-paper orchestration that discovers inputs, selects a mode, and persists
  JSON and Markdown reports.
- `io.py` and `types.py`: validation, normalization, deterministic candidate
  identity, and the report data contracts shared by the verifier modules.
- `v1.py`: adapter from verifier rows to the shared production matcher, plus
  research-only evidence classification, summaries, and Markdown rendering.
- `match.py`, `scoring.py`, `match_status.py`, and `recovery.py`: the frozen
  threshold, lookahead, and reorder-recovery implementation used only by the
  historical verifier and legacy research tools.
- `reference_analysis.py`: optional comparison of gold reference annotations
  with resolved references attached to confirmed statement identities.
- `report.py` and `historical_reports.py`: historical report construction and
  strict read-only validation of frozen report artifacts.
- `evaluation_v1.py`, `policy_eval.py`, and `policy_selection.py`: labeled-corpus
  evaluation, legacy profile experiments, and promotion guardrails used by the
  surrounding `s06_analysis` research scripts.

## How it works

1. `verify_paper()` loads and validates one gold paper, discovers its selected
   model output, and normalizes candidates in part-file order.
2. Modern mode converts the rows for
   `doc_processing.matching.statement_alignment.align_statements()`, runs the
   pinned production policy once with untrusted input order, and derives
   selected, confirmed, and retained research views from that result. A selected
   identity is confirmed when its evidence tier is `exact` or `full_body`; there
   is no additional pairwise command gate.
3. Historical mode instead scans candidates with configurable fuzzy thresholds,
   lookahead, coverage acceptance, and optional reorder recovery.
4. If requested, reference analysis joins `resolved_statements.json` back to
   candidates by part file and position, then compares reference mentions and
   resolved targets.
5. The engine writes a versioned report beside the selected model output. Modern
   mode also writes a compact Markdown companion and never overwrites the
   historical `verification_report.json`.

## Usage

The supported batch entry point is:

```bash
python -m research_pipeline.s06_analysis.statement_verifier \
  --paper-id <paper-id> --data-dir <data-root> \
  --processed-dir <processed-root> [--model <model>]
```

Use `--all` instead of `--paper-id` to verify every discovered gold file.
Modern mode is the default; `--mode historical` must be explicit before legacy
threshold, selection, coverage, or recovery options are accepted. Callers that
already own paths and configuration can use `engine.verify_paper()` directly.

Analysis scripts under the parent directory also import loaders, DTOs,
`compare_paper_v1()`, reference analysis, and the historical `compare_paper()`
directly. These are research seams rather than a curated package-level API;
`__init__.py` intentionally exports no convenience surface.

## Key invariants

- Gold statement indices are one-based. Candidate `global_index` values are
  zero-based, immutable within a report, and assigned after deterministic
  sorting by part number, filename, and response position.
- Missing output/model directories, malformed candidate files, or invalid gold
  schemas make a run non-comparable and raise `VerifierInputError`; malformed
  individual response items are skipped and retained as report warnings.
- Modern policy settings may classify shared pair evidence but cannot change the
  production core's one-to-one assignment. Confirmed identities are a subset of
  selected identities, confirmation depends only on the `exact` and `full_body`
  evidence tiers, and reference analysis sees only confirmed selections.
- Reference analysis requires exactly one candidate input root so resolved
  indices cannot collide across separately loaded roots. Missing or malformed
  resolved-reference data is reported as unavailable rather than changing the
  statement matching result.
- Report schema, policy, normalization, semantic hashes, and input corpus hashes
  are provenance contracts. Historical reports remain historical evidence and
  must not be interpreted as runnable modern profiles.
