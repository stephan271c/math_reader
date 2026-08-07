# Research Report Manifest Fixture

This directory is the checked-in golden corpus for deterministic research-report
manifest generation. It lets the manifest tests exercise the programmatic API
and CLI against the same small textual-policy inputs, including file hashes,
coverage claims, metrics, promotion criteria, and the final semantic digest.

It does not contain a full research report or production evaluation corpus.
Row-level analysis outputs belong in the ignored `reports/` workspace or CI
artifacts; this fixture owns only the compact provenance contract.

## Structure

- `corpus.json` and `labels.csv`: minimal hashed corpus and human-review label
  inputs. Their basenames and bytes appear in the generated manifest.
- `policy.json`, `summary_metrics.json`, and `promotion_criteria.json`: CLI input
  objects for the policy configuration, required textual-policy metrics, and
  recall non-regression gate.
- `expected_manifest.json`: byte-for-byte expected output from
  `ResearchReportManifest.to_json()` and the manifest CLI.

The sole consuming owner is
`tests/doc_processing/research_pipeline/test_research_report_manifest.py`. The
production entry points under test are `ResearchReportManifest`,
`write_report_manifest()`, and
`doc_processing.research_pipeline.s06_analysis.research_report_manifest.main()`.

## How it works

```text
corpus + labels + policy/metrics/promotion JSON
    -> validate provenance and textual-policy claims
    -> hash each named input and each input set
    -> serialize a timestamp-free manifest
    -> compute semantic_sha256
    -> compare exact bytes with expected_manifest.json
```

The tests build the manifest once through the dataclass and twice through the
CLI. All outputs must be identical to one another and to the checked-in golden.
Separate negative cases use these inputs to distinguish absent evidence from an
observed numeric zero.

## Usage

Run the owning test from `backend` after activating the project environment:

```bash
uv run pytest tests/doc_processing/research_pipeline/test_research_report_manifest.py
```

Treat `expected_manifest.json` as derived data. Regenerate it only when an
intentional schema or serialization change also updates the test expectations;
do not hand-edit hashes independently of their source fixtures.

## Key invariants

- Serialization is compact, key-sorted, UTF-8 JSON with one trailing newline.
  Timestamps are deliberately omitted so repeated runs are byte-stable.
- Input records use stable basenames and SHA-256 digests. Changing
  `corpus.json` or `labels.csv` necessarily changes their set digest and the
  manifest's semantic digest.
- The fixture models `caller_supplied_labeled_incomplete` coverage: a label file
  is required and the known one-paper gap must remain explicit.
- Textual-policy manifests require all seven checked summary metrics and
  `recall_non_regression: true`; missing metrics are not equivalent to zero.
- `policy.json`, `summary_metrics.json`, and `promotion_criteria.json` must each
  remain non-empty JSON objects because the CLI reads them as object-valued
  manifest fields.
- `expected_manifest.json` contains the exact fixture-relative input names, not
  temporary test paths, because manifest hashing records file basenames.
