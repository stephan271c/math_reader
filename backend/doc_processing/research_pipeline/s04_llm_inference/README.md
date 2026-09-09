# LLM Inference and Reference Audit

This stage runs model-backed extraction over OCR Markdown chunks and optionally
audits the references in those extracted statements. It bridges the split Markdown
produced after OCR with the model-specific part artifacts consumed by reference
post-processing and research evaluation.

The stage owns request projection, job scheduling, resume behavior, and persistence
of inference and audit artifacts. Provider communication belongs to
`doc_processing.llm_io`; extraction schema validation belongs to
`doc_processing.extraction`; cross-part reference merging and resolution belong to
`s05_postprocess`.

## Structure

- `run_llm_inference.py`: CLI and async runner for sending each
  `split/<paper_id>_part_<n>.md` chunk to a model and writing a normalized extraction
  part JSON.
- `run_llm_reference_audit.py`: CLI and async runner that projects extraction rows
  into single-statement or same-part batch requests, then writes one separate audit
  report per source part.
- `reference_audit_batch_validation.py`: validates that every batch result routes to
  exactly one scheduled source-part and statement-index pair before persistence.
- `runner_helpers.py`: shared input discovery, stable de-duplication, resume
  partitioning, dry-run output, logging, and signal-handler setup.
- `shutdown.py`: cooperative process-wide shutdown state shared by both runners.
- `prompts/extract_refs.md`: the reference-audit request and response contract. The
  statement-extraction prompt is shared from `doc_processing/prompts/`.

The primary entry points are the two runner modules' `main()` functions. Their
`process_files_async()` functions support tests and programmatic research runs;
`StatementJob` and `StatementBatchJob` define the audit request boundary.

## How it works

The two flows are independent and never overwrite one another:

```text
split Markdown chunk
  -> LiteLLM request -> strict extraction normalization
  -> llm_output/<model>/<paper_id>_part_<n>.json

extraction part JSON
  -> statement projection -> optional same-part batching -> LiteLLM audit
  -> batch routing validation
  -> llm_output/<audit-model>/<paper_id>_part_<n>.reference_audit.json
```

Extraction sends the entire chunk, requires canonical statement identity and content
fields, and normalizes optional fields before persistence. Reference audit sends
statement/proof text, existing references, local equations, and identity metadata;
it assesses that evidence without regenerating or mutating the source part.

## Usage

Run either CLI as a module from the backend environment. Inputs may be explicit part
files or broader roots; discovery selects only the appropriate split Markdown or
source-model JSON artifacts.

```bash
python -m doc_processing.research_pipeline.s04_llm_inference.run_llm_inference \
  <processed-root> --prompt doc_processing/prompts/extract_statements.md

python -m doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit \
  <processed-root> --source-model GLM-5
```

Both runners skip validated current outputs by default, accept `--force` to replace
their own derived artifacts, and support `--dry-run`. Model directory names and output paths
must be constructed through `research_pipeline.llm_artifacts.model_paths`, including
its slash-to-underscore model-name sanitization.

## Key invariants

- Split and output artifacts share the `<paper_id>_part_<n>` stem. Extraction inputs
  must live in a `split/` directory whose parent matches that paper ID.
- An extraction completion with malformed required fields is rejected before any
  part JSON is written. The normalizer rejects legacy wrappers, alternate required
  field names, and invalid statement types, while missing or malformed optional
  fields are replaced with safe canonical values and undeclared fields are dropped.
- Audit artifacts are siblings of source-model outputs and never modify the source
  extraction JSON. Downstream merging is an explicit `s05_postprocess` operation.
- Audit batches never cross part boundaries, contain unique statement indices, and
  are greedily bounded by serialized character count. One oversized statement still
  runs alone.
- A part audit is written only after every valid source statement has a routed result.
  Invalid source rows are counted separately; parse and request failures remain
  explicit per-statement result rows.
- Resume requires a valid output plus a companion manifest binding its schema,
  source path and SHA-256, output SHA-256, model, prompt, and result-affecting
  configuration. Malformed, partial, stale, or wrong-model artifacts are recomputed.
  Both files use same-directory atomic replacement. Overlapping input roots are
  resolved and de-duplicated before jobs are indexed.
- The first termination signal stops new scheduling while allowing in-flight work to
  finish; a second signal exits immediately. Incomplete part audits are not written.

### Retry configuration

Both extraction and reference audit resolve only research LLM settings.
`--llm-retries-after-initial` (0–10) overrides `LLM_RETRIES_AFTER_INITIAL`
in the environment, then the repository `.env`, then the existing default of 2.
Programmatic callers can pass `llm_retries_after_initial` with the same precedence.
Unrelated application settings are ignored, so offline runs do not validate
database, application provider, or deployment configuration.
