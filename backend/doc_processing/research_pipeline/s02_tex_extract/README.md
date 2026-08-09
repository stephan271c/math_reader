# TeX Statement Extraction

This stage converts downloaded arXiv source archives into the research corpus's
gold `statements.json` artifacts. It adapts the historical bucket-and-paper layout
to the typed TeX extractor, then projects typed statements, proofs, references,
reference targets, source locations, and AUX metadata into the legacy JSON schema
consumed by analysis tools.

TeX parsing, source-graph discovery, AUX compilation, and canonical reference
resolution live in `doc_processing.tex_source` and `doc_processing.latex_utils`.
Archive acquisition belongs to `s01_ingest`; OCR and LLM candidate generation are
separate paths, and comparison against those candidates belongs to `s06_analysis`.

## Structure

- `extract_statements_from_tex.py`: primary CLI and orchestration layer. It locates
  papers, materializes source, invokes typed extraction, writes `statements.json`,
  and optionally removes downloaded and extracted source artifacts.
- `source_archive_utils.py`: adapts `<paper_id>_source.tar.gz` archives to the
  bounded shared archive materializer and reuses a non-empty
  `<paper_id>_source/` tree when the named archive is still present.
- `legacy_serialization.py`: terminal schema adapter from `TexExtractionResult` to
  the historical payload. It owns statement ordering, proof attachment, reference
  projection, `ref_objects`, source provenance, and the compact AUX summary.
- `gold_publication.py`: typed gold-eligibility checks, normalized old/new
  membership comparison, durable staging, and same-directory atomic publication.
- `verify_extracted_statements.py`: diagnostic CLI that re-runs production statement
  discovery and compares per-type environment counts with persisted JSON. It also
  emits source spans useful for investigating discrepancies.

The extraction and verification modules are the executable entry points. The
package `__init__.py` intentionally exposes no convenience API.

## How it works

```text
data/<bucket>/<paper>/<paper>_source.tar.gz
    -> bounded materialization as <paper>_source/
    -> shared compiler-guided source-graph, statement, proof, AUX, and reference extraction
    -> legacy terminal projection
    -> data/<bucket>/<paper>/statements.staged.json
    -> eligibility checks and atomic replacement of statements.json
```

`process_paper()` uses a best-effort AUX compiler by default and a selected
`ReferencePolicy`. Extraction statuses `unavailable` and `invalid` do not produce
a payload. Every available candidate is staged, but only a compiler-guided result
with an exact selected-attempt recorder trace, trusted occurrence order,
consistent statement positions, and no theorem-evidence/zero-statement
contradiction can replace the prior gold file. Static fallback remains useful to
application ingestion but is never eligible research gold. Batch processing walks
bucket directories in sorted order and skips non-paper files.

The verification path independently extracts source statement records with the
same discovered theorem environments and aliases, then compares counts by canonical
type. An `ok` result means the counts agree; it does not prove that statement text,
proof ownership, or reference links are semantically correct.

## Usage

From `backend/`, run the extraction CLI for one paper or a corpus selection:

```bash
uv run python -m doc_processing.research_pipeline.s02_tex_extract.extract_statements_from_tex \
  --paper-id <paper-id> --data-dir ../data --reference-profile gold
```

Use `--all` or `--subdir <bucket>` for batches. The `gold` profile is the default;
reference scope and guarded parsing options are explicit CLI policy inputs. Use
`--no-aux-compile` only for diagnostic static extraction. Such a run is explicitly
untrusted and stages without replacing gold.

To audit extraction counts after writing artifacts:

```bash
uv run python -m doc_processing.research_pipeline.s02_tex_extract.verify_extracted_statements \
  --all --data-dir ../data
```

Programmatic orchestration should normally call `process_paper()` or
`process_all_papers()`. Consumers that already hold a `TexExtractionResult` can use
`legacy_payload_from_result()` for the same persisted projection.

## Key invariants

- `statements.json` is a compatibility contract: persisted rows are a projection of
  canonical typed extraction, not an independent parser implementation.
- Existing gold is replaced with a same-directory atomic rename only after all
  typed trust and ordering invariants pass. Failed and untrusted runs preserve the
  old artifact and leave the candidate staged for inspection.
- When old gold is available, the CLI reports normalized shared, old-only, and
  new-only statement membership counts for observability; these counts are not
  admission thresholds.
- Statement indices and reference target indices are zero-based and follow stable
  extraction order. References to statements and standalone `ref_objects` use
  explicit collection-plus-index identities.
- Only structurally owned proofs attach to statements. Direct self-statement
  references and target kinds outside the legacy projection are omitted.
- Source provenance retains relative paths; basenames alone are not sufficient for
  multi-file archives with duplicate filenames.
- A non-empty materialized source directory is reused when its named archive is
  still present. `--cleanup` removes both that directory and the original archive
  only after eligible `statements.json` has been published.
- Reference-profile, scope, and AUX choices affect output semantics and should be
  treated as part of the artifact's provenance.
