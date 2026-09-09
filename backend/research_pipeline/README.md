# Offline Research Pipeline

This package builds and evaluates the file-backed mathematical-statement research
corpus. Its numbered stages acquire an open-license arXiv sample, derive TeX gold
artifacts, accept externally produced OCR Markdown, run LLM statement extraction and
reference audits, post-process references, and produce offline evaluation evidence.

The package owns research CLIs, historical artifact adapters, and reproducibility
contracts. It is not part of the application ingestion runtime and does not own OCR,
database persistence, HTTP routes, or the production matching and reference-resolution
implementations. Research stages call those shared `doc_processing` cores when an
evaluation must measure current behavior.

## Structure

- `s01_ingest/`: selects a deterministic open-license math sample and downloads
  bounded PDF/source artifacts into the historical bucketed corpus layout.
- `s02_tex_extract/`: converts source archives into gold `statements.json` through
  the typed TeX extractor and a legacy compatibility projection. See its README.
- `s03_ocr_prep/`: documents the handoff to external OCR and the Markdown layout
  expected by the shared splitter; this repository does not run OCR itself.
- `s04_llm_inference/`: extracts normalized statements from split Markdown and writes
  separate LLM reference-audit artifacts. See its README.
- `s05_postprocess/`: optionally merges reference audits, resolves references across
  a paper's parts, and attaches programmatic audit results. See its README.
- `s06_analysis/`: verifies gold against candidates and runs bounded comparisons,
  sweeps, diagnostics, review-queue builders, and production-policy replays. See its
  README.
- `llm_artifacts/`: shared `<paper_id>_part_<n>` naming, model-directory sanitization,
  and discovery rules used by LLM producers and consumers.
- `workspace.py`: repository-relative defaults for `data/`, `processed_output/`, and
  ignored `reports/` storage.

## How it works

TeX gold and OCR/LLM candidates are parallel branches, not successive rewrites of
the same artifact:

```text
arXiv metadata -> s01 -> data/<bucket>/<paper>/{PDF, source archive}
                                  |                  |
                                  |                  +-> s02 -> statements.json (gold)
                                  v
                         external OCR -> Markdown -> shared splitter
                                  -> split/*_part_*.md
                                  -> s04 -> llm_output/<model>/*_part_*.json
                                             |-> separate reference audit
                                             v
                                  s05 -> merged parts / resolved_statements.json

gold + candidate/resolved artifacts + reviewed labels -> s06 -> reports and queues
```

## Usage

Run the specific stage module needed from `backend/` with the project virtual
environment active. There is no supported command that automatically executes all
six stages. Research dependencies are installed with `uv sync --group research`;
production images use `--no-default-groups` and omit this source package.

The former `doc_processing.research_pipeline` module prefix is now
`research_pipeline`; no compatibility modules remain under `doc_processing`.
For example, from `backend/`:

```sh
source .venv/bin/activate
uv run python -m research_pipeline.s04_llm_inference.run_llm_inference --help
uv run python -m research_pipeline.s05_postprocess.resolve_statement_references --help
uv run python -m research_pipeline.s06_analysis.run_verify_gold_set --help
```

Existing repository `data/`, `processed_output/`, and `reports/` roots are
unchanged; no corpus artifacts moved. Common entry points under `research_pipeline` are:

- `s01_ingest.download_arxiv_papers` for acquisition;
- `s02_tex_extract.extract_statements_from_tex` for TeX gold generation;
- `doc_processing.markdown.splitting` after the external OCR handoff;
- `s04_llm_inference.run_llm_inference` and `run_llm_reference_audit` for model work;
- `s05_postprocess.merge_reference_audits` and `resolve_statement_references` for
  reference enrichment;
- `s06_analysis.statement_verifier` for routine gold-versus-candidate verification.

Use each child README and `python -m <module> --help` for its accepted roots, policy
flags, and output shape. Programmatic callers should import the narrow module-level
contract or function rather than treating this package as a library facade.

## Key invariants

- Stage boundaries are persisted artifact contracts. Paper IDs, bucket placement,
  part stems, zero-based statement indices, model names, and schema versions must
  remain stable across producers and consumers.
- Gold TeX statements and OCR/LLM candidates have different provenance. Neither is a
  cache or in-place refinement of the other.
- Audit and evaluation stages preserve their source artifacts by default. Merged
  outputs, resolved outputs, reports, and repair outputs use explicit destinations;
  any in-place repair requires a dedicated opt-in flag.
- External OCR must satisfy `s03_ocr_prep/OCR_HANDOFF.md` before splitting. The
  research package does not infer missing paper or bucket identities from arbitrary
  filenames.
- Current production behavior, historical checkpoints, and counterfactual policies
  must remain labeled separately in analysis; a favorable report does not promote a
  policy into production.
- Large row-level outputs belong in ignored workspace/report storage. Commit durable
  labels, compact summaries, manifests, and focused fixtures according to the
  research artifact policy.
