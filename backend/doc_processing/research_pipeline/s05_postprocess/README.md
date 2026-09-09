# Reference Post-processing

This stage turns per-part LLM statement artifacts into reference outputs that are
ready for downstream analysis. It owns two related operations: merging a separate
LLM reference audit back into part JSON, and resolving references across all parts
of one paper while attaching an independent programmatic audit.

Reference parsing and target selection live in the shared `doc_processing.references`
and `doc_processing.latex_utils` packages. The preceding `s04_llm_inference` stage
produces model and reference-audit artifacts; `s06_analysis` evaluates the resulting
links and audit policies.

## Structure

- `merge_reference_audits.py`: CLI and reusable merge policies for combining
  `*.reference_audit.json` results with their source `*_part_*.json` files. It
  defaults to a distinct output-model directory; callers choose that directory.
- `resolve_statement_references.py`: production facade over the shared
  cross-part resolver. It writes `resolved_statements.json` and then attaches
  programmatic audit fields and totals.
- `reference_mentions.py`: research-facing projection from canonical typed
  reference mentions to the legacy dictionary schema used by merge validation.
- `programmatic_reference_audit/`: independently extracts and compares references
  from statement text. See its README for comparison identities and policy rules.

## How it works

The LLM-audit merge and final resolution are separate entry points; callers may
choose the source-model directory produced directly by inference or a merged model
directory as the resolver input.

```text
source part JSON + LLM audit JSON
              -> merge policy -> sibling model directory of part JSON

one paper's model directory
              -> shared cross-part resolver
              -> programmatic audit attachment
              -> resolved_statements.json
```

The default `audit_authoritative` merge replaces a statement's references with
the audited list, optionally retaining original citation-bearing references whose
text is still present. The alternative `glm_validate_internal` policy preserves
GLM citations, validates internal statement and equation references against the
statement/proof surface, and uses uniquely selected audit references as repairs.
Both policies can record statement-level `reference_merge` provenance.

## Usage

Run the merge CLI as a module with one or more processed-output roots, model
directories, or explicit part files. Its discovery logic pairs source files and
audit files by statement index and writes merged parts under
`llm_output/<output-model>/`.

```bash
python -m doc_processing.research_pipeline.s05_postprocess.merge_reference_audits \
  <input-path> --source-model GLM-5 --audit-model reference-audit-GLM-5
```

For a single paper, invoke the resolver facade on the selected model directory:

```bash
python -m doc_processing.research_pipeline.s05_postprocess.resolve_statement_references \
  --input <paper-dir>/llm_output/<model>
```

Python callers can use `merge_part_file()` or the statement-level merge functions
for controlled merging, and `resolve_directory()` for the full resolution-plus-
audit operation. `extract_references_from_text()` is a schema adapter used by the
merge validation path, not a second reference parser.

## Key invariants

- Source part filenames follow the `<paper_id>_part_<n>.json` contract, and LLM
  audit rows are joined to source statements by zero-based `statement_index`.
- The default merge output is a distinct sibling model directory, so source parts
  and audit reports remain unchanged. Keep `--output-model` different from
  `--source-model`; the CLI does not reject an in-place model name.
- Citation extras are retained only when their raw or citation text is present in
  the statement or proof, and canonical/citation-item duplicates are suppressed.
- `glm_validate_internal` replaces an unsupported internal reference only when a
  surface-supported audit candidate is uniquely preferred; otherwise it records
  the failure and keeps the original reference.
- Programmatic audit attachment runs after shared resolution, so its comparisons
  cannot influence target selection or equation bounding-box links.
- Resolver input is one model directory for one paper, and its part files are
  consumed in sorted filename order.

`reference_files.py` owns sorted part-file loading, unreadable-file accounting,
research OCR artifact discovery, directory summaries, and unresolved console output.
It calls shared `doc_processing.references.resolver.resolve_references()`;
`resolve_statement_references.resolve_directory()` attaches audits only afterward.
