# Architecture

## 1. System Overview

This repository implements an offline, file-based pipeline for building and evaluating a dataset of mathematical statements extracted from arXiv papers.

At a high level, the system now has four cooperating tracks:

1. Gold extraction track (source TeX):
- downloads source archives, extracts theorem-like statements and proofs, and links source-side references, equations, and bibliography objects into canonical `statements.json` artifacts under `data/`.

2. LLM extraction track (OCR markdown):
- consumes OCR markdown chunks, sends them through provider-specific inference runners, and normalizes raw model payloads into per-part JSON artifacts under `processed_data/` or `processed_output/`.

3. Reference resolution and audit track:
- resolves intra-paper statement/equation references across part files, audits model-produced references against programmatic extraction, and can write corrected or merged part outputs into sibling `llm_output/<model>/` directories.
- recent tracked changes added a dedicated OpenRouter-compatible reference-audit runner plus an audit-merge stage; current uncommitted work adds a targeted numeric-reference audit/repair utility for theorem/example labels.

4. Verification and analysis track:
- compares gold statements against candidate outputs, optionally incorporates resolved reference data, and emits per-paper verification reports plus aggregate diagnostics under `reports/`.

The architecture remains contract-first and storage-driven: each stage reads artifacts from disk, writes deterministic next-stage artifacts, and can be rerun independently.

## 2. Core Components

### 2.1 Pipeline Stages (`scripts/pipeline`)

#### `s01_ingest`
- `select_open_license_math_papers.py`: filters the arXiv metadata snapshot to open-license math papers.
- `sample_papers_csv.py`: deterministic sampling for experiment subsets.
- `download_arxiv_papers.py`: rate-limited, resumable downloader that stores paper assets in bucketed directories (`1-100`, `101-200`, ...).

#### `s02_tex_extract`
- `extract_statements_from_tex.py`: gold extraction entrypoint; orchestrates source extraction, environment discovery, statement parsing, AUX compilation, equation candidate discovery, bibliography extraction, and reference linking.
- `latex_parser/`: modular TeX parser package:
  - `environment_discovery.py`: discovers theorem-like environments and maps them to canonical statement types.
  - `statement_extraction.py` and `text_utils.py`: parse statements/proofs while tracking spans and line numbers.
  - `reference_extraction.py`, `reference_linking.py`, `label_index.py`, and `equation_candidates.py`: extract raw mentions and link them to statements, equations, and `ref_objects`.
  - `bibliography.py`, `non_math_labels.py`, `policy.py`, `constants.py`, and `cleanup.py`: bibliography registry, scope filtering, parser policy, and support code.
- `source_archive_utils.py`: archive detection, extraction, TeX discovery, and best-effort AUX compilation.
- `verify_extracted_statements.py`: consistency checks between raw TeX findings and persisted gold artifacts.

#### `s03_ocr_prep`
- `OCR_HANDOFF.md`: external OCR contract for how markdown is staged into the repository.
- `split_ocr_markdown.py`: splits OCR markdown into bounded theorem-aware chunks.
- `count_split_markdown.py`: utility for chunk inventories.

#### `s04_llm_inference`
- `run_openrouter_inference.py`: async OpenAI-compatible runner for statement extraction over split markdown.
- `run_nvidia_inference.py`: async SSE-based inference runner with similar retry/concurrency behavior.
- `run_gemini_inference.py`: Gemini CLI runner.
- `run_openrouter_reference_audit.py`: secondary audit runner that reads normalized per-part LLM JSON, re-queries an audit model per statement or statement batch, and writes per-part `*.reference_audit.json` reports into sibling model directories.

#### `s05_postprocess`
- `parse_llm_response_json.py`: extracts and normalizes response arrays from provider-specific raw payloads.
- `repair_llm_outputs.py`: targeted re-query/merge workflow for truncated or malformed extractions.
- `resolve_statement_references.py`: thin CLI facade for cross-part reference resolution.
- `reference_resolution/`: modularized resolution subsystem introduced in recent commits:
  - `resolver.py`: flattens part files, builds statement/equation registries, scores candidate targets, and resolves absolute, semantic, and equation references.
  - `classification.py`: enriches extracted reference objects with analysis metadata and normalized variants.
  - `grouped_mentions.py`: expands grouped references such as ranges or coordinated locators into atomic mentions.
  - `equations.py`: optional bbox-assisted equation linking.
  - `audit.py`: compares programmatic reference extraction against structured reference objects and emits mismatch diagnostics.
- `merge_reference_audits.py`: merges `*.reference_audit.json` outputs back into sibling model directories, either treating audit output as authoritative or using it selectively to validate/repair internal references while optionally preserving citation extras.
- `migrate_llm_output_layout.py` and `convert_glm5_output_format.py`: migration utilities for older artifact layouts.

#### `s06_analysis`
- `run_verify_gold_set.py`: pipeline entrypoint into the verifier CLI.
- `compare_llm_outputs.py`: LLM-vs-LLM comparison using verifier primitives.
- `analyze_reference_quality.py`: aggregate gold/reference linkage quality reporting.
- `analyze_resolved_reference_mismatches.py`: summarizes mismatch categories from `resolved_statements.json`.
- `audit_numeric_reference_targets.py`: targeted audit/repair tool for numeric theorem/example targets in model outputs; currently uncommitted but structurally consistent with the analysis/remediation layer.
- `calculate_token_usage.py`, `find_recent_reports.py`, and `migrate_gold_proof_schema.py`: operational utilities and schema migration support.

### 2.2 Shared Library: `llm_io`

Cross-stage helpers for LLM artifact contracts and provider integration:
- `model_paths.py`: sanitizes model names and builds canonical paths for standard outputs and reference-audit outputs.
- `discovery.py`: discovers part files, reports, and paper IDs from on-disk LLM artifacts.
- `payloads.py`: extracts text from heterogeneous provider payloads, recovers embedded JSON, and normalizes parsed response arrays.
- `openrouter.py`: shared OpenRouter-compatible client creation, retry logic, rate-limit logging, and graceful shutdown handling reused by multiple runners.

### 2.3 Shared Library: `latex_utils`

Pipeline-independent normalization/parsing helpers:
- `normalization.py`: canonical label/type normalization.
- `reference_parsing.py`: absolute reference, sub-locator, and equation-label parsing.
- `citation_parsing.py`: citation token/group parsing used by resolution, audits, and verifier reference analysis.
- `aliases.py`: canonical type alias groups shared across parser and audits.

This package is intentionally decoupled from `scripts.pipeline`; tests enforce that boundary.

### 2.4 Verification Engine: `statement_verifier`

Reusable verification package for statement-level and reference-aware evaluation:
- `cli.py` and `__main__.py`: CLI surface.
- `engine.py`: orchestrates per-paper verification, optional resolved-reference loading, report generation, and status computation.
- `io.py`: loads gold statements, candidate outputs, model directories, and resolved reference artifacts.
- `normalize.py`, `scoring.py`, `match.py`, and `recovery.py`: normalization, fuzzy scoring, ordered matching, and reorder recovery.
- `reference_analysis.py`: optional additive reference-aware analysis layered on top of statement matching.
- `report.py` and `types.py`: structured report objects, summaries, and serialization.
- `policy_eval.py`: multi-profile evaluation across dataset slices.

### 2.5 Test Suite (`tests/`)

Unit and integration tests cover:
- TeX extraction, bibliography handling, and reference linking edge cases.
- OCR chunking and LLM payload normalization.
- Reference resolution classification, grouped mention expansion, equation linking, and mismatch audits.
- Reference-audit runner behavior and audit merge policies.
- Verifier matching, reference-aware analysis, and import boundary policies.
- Current uncommitted work adds coverage for numeric reference target auditing/repair.

## 3. File Tree

Large dataset directories are shown at a high level; generated artifacts inside them are intentionally not expanded.

```text
.
├── AGENTS.md                         # local repo instructions for this agent
├── README.md                         # runbook and artifact contracts
├── architecture.md                   # this document
├── pyproject.toml                    # Python project metadata and dependencies
├── uv.lock                           # dependency lockfile
├── NEW.md                            # default statement-extraction prompt
├── extract_ref_prompt.md             # original reference-audit prompt
├── extract_ref_prompt2.md            # newer batched reference-audit prompt
├── rerun_prompt2_shutdown_parts.sh   # reruns interrupted reference-audit parts (uncommitted)
├── latex_utils/
│   ├── aliases.py
│   ├── citation_parsing.py
│   ├── normalization.py
│   └── reference_parsing.py
├── llm_io/
│   ├── discovery.py
│   ├── model_paths.py
│   ├── openrouter.py
│   └── payloads.py
├── scripts/
│   ├── diagnostics/                  # one-off API/debug tooling
│   │   ├── check_glm_api.py
│   │   ├── check_nvidia_api.py
│   │   ├── debug_llm_json.py
│   │   └── inspect_snapshot_schema.py
│   └── pipeline/
│       ├── s01_ingest/
│       │   ├── download_arxiv_papers.py
│       │   ├── sample_papers_csv.py
│       │   └── select_open_license_math_papers.py
│       ├── s02_tex_extract/
│       │   ├── extract_statements_from_tex.py
│       │   ├── source_archive_utils.py
│       │   ├── verify_extracted_statements.py
│       │   └── latex_parser/
│       │       ├── bibliography.py
│       │       ├── environment_discovery.py
│       │       ├── equation_candidates.py
│       │       ├── label_index.py
│       │       ├── non_math_labels.py
│       │       ├── policy.py
│       │       ├── reference_extraction.py
│       │       ├── reference_linking.py
│       │       ├── statement_extraction.py
│       │       └── text_utils.py
│       ├── s03_ocr_prep/
│       │   ├── OCR_HANDOFF.md
│       │   ├── count_split_markdown.py
│       │   └── split_ocr_markdown.py
│       ├── s04_llm_inference/
│       │   ├── run_gemini_inference.py
│       │   ├── run_nvidia_inference.py
│       │   ├── run_openrouter_inference.py
│       │   └── run_openrouter_reference_audit.py
│       ├── s05_postprocess/
│       │   ├── convert_glm5_output_format.py
│       │   ├── merge_reference_audits.py
│       │   ├── migrate_llm_output_layout.py
│       │   ├── parse_llm_response_json.py
│       │   ├── repair_llm_outputs.py
│       │   ├── resolve_statement_references.py
│       │   └── reference_resolution/
│       │       ├── audit.py
│       │       ├── classification.py
│       │       ├── equations.py
│       │       ├── grouped_mentions.py
│       │       └── resolver.py
│       └── s06_analysis/
│           ├── analyze_reference_quality.py
│           ├── analyze_resolved_reference_mismatches.py
│           ├── audit_numeric_reference_targets.py
│           ├── calculate_token_usage.py
│           ├── compare_llm_outputs.py
│           ├── find_recent_reports.py
│           ├── migrate_gold_proof_schema.py
│           ├── run_verify_gold_set.py
│           └── run_verify_gold_set_1_100.sh
├── statement_verifier/
│   ├── __main__.py
│   ├── cli.py
│   ├── engine.py
│   ├── io.py
│   ├── match.py
│   ├── normalize.py
│   ├── policy_eval.py
│   ├── recovery.py
│   ├── reference_analysis.py
│   ├── report.py
│   ├── scoring.py
│   └── types.py
├── tests/
│   ├── test_audit_numeric_reference_targets.py
│   ├── test_extract_statements.py
│   ├── test_merge_reference_audits.py
│   ├── test_openrouter_reference_audit.py
│   ├── test_reference_aware_verifier.py
│   ├── test_reference_resolution_*.py
│   └── test_verify_gold_set.py
├── data/                             # source archives and gold `statements.json`
├── processed_data/                   # OCR markdown, split parts, some LLM artifacts
├── processed_output/                 # normalized, resolved, and merged LLM outputs
├── reports/                          # aggregate analyses and benchmark outputs
├── math_papers_open_license.csv      # filtered dataset manifest
└── math_papers_sample_1000.csv       # experiment sample manifest
```

## 4. Data Flow & Interactions

### 4.1 Primary End-to-End Flow

1. Metadata filtering and sampling:
- input: arXiv metadata snapshot.
- output: `math_papers_open_license.csv`, `math_papers_sample_1000.csv`.

2. Download and source staging:
- input: sampled CSV.
- output: `data/<bucket>/<paper_id>/` containing source archive, extracted source tree, and optional PDF.

3. Gold extraction from TeX:
- input: extracted source tree.
- processing: discover theorem environments, parse statements/proofs, compile AUX mappings, extract/link references, build equation and bibliography registries.
- output: `data/<bucket>/<paper_id>/statements.json` plus source-side `ref_objects`.

4. OCR prep and chunking:
- input: OCR markdown under `processed_data/.../<paper_id>/`.
- output: `split/*_part_*.md` chunk files.

5. LLM inference:
- input: split markdown chunks plus prompt assets.
- output: raw per-chunk provider payloads under `llm_output/<model>/`.

6. Postprocess normalization:
- processing: extract response text, recover JSON, normalize response arrays, optionally repair malformed/truncated outputs.
- output: normalized part JSON with `response` arrays.

7. Cross-part reference resolution:
- processing: flatten normalized part files, build per-paper statement/equation registries, resolve absolute/semantic/equation references, and attach audit diagnostics.
- output: `resolved_statements.json` inside the target model directory.

8. Verification and analysis:
- input: gold `statements.json` plus normalized/resolved model outputs.
- output: per-paper `verification_report.json` plus aggregate reports in `reports/`.

### 4.2 Reference Audit and Remediation Flow

1. `run_openrouter_reference_audit.py` reads normalized `llm_output/<source-model>/*_part_*.json`.
2. It emits `llm_output/<audit-model>/*_part_*.reference_audit.json`, one aggregate audit report per source part.
3. `merge_reference_audits.py` combines those audit reports with the source part JSON and writes a new sibling `llm_output/<output-model>/*_part_*.json` model directory.
4. `audit_numeric_reference_targets.py` can analyze or conservatively rewrite numeric theorem/example targets either in place or into a mirrored output tree.
5. `analyze_resolved_reference_mismatches.py` and `statement_verifier.reference_analysis` consume resolved artifacts for higher-level diagnostics.

This branch is a sidecar remediation pipeline rather than a replacement for the primary extraction flow: it operates on existing model outputs and produces alternative, more-audited artifacts.

### 4.3 Primary On-Disk Contracts

- Gold statements: `data/*/<paper_id>/statements.json`
- OCR chunks: `processed_data/*/<paper>/<paper>/<paper>/split/*_part_*.md`
- Raw or normalized model output: `.../llm_output/<model>/*_part_*.json`
- Reference audit report: `.../llm_output/<audit-model>/*_part_*.reference_audit.json`
- Merged audit output: `.../llm_output/<output-model>/*_part_*.json`
- Resolved references report: `.../llm_output/<model>/resolved_statements.json`
- Verification report: `.../llm_output/<model>/verification_report.json`
- Aggregate analysis outputs: `reports/**`

`resolved_statements.json` is the key bridge artifact between postprocessing and reference-aware verification: it carries flattened statements, resolution summaries, and per-statement mismatch metadata that can be consumed independently of the original part files.

### 4.4 Component Interactions

- `s02_tex_extract` and `s05_postprocess` share canonical normalization and parsing through `latex_utils`.
- `s04_llm_inference`, `s05_postprocess`, `s06_analysis`, and `statement_verifier` share path discovery and payload normalization through `llm_io`.
- `run_openrouter_inference.py` and `run_openrouter_reference_audit.py` both depend on `llm_io.openrouter` for client setup, retry policy, and graceful shutdown handling.
- The `s05` resolver reuses `s02` reference policy and extraction logic to compare model-produced references against programmatic surface extraction.
- `statement_verifier.engine` loads resolved artifacts through `statement_verifier.io` and delegates optional reference-aware scoring to `reference_analysis.py` without changing base statement matching behavior.
- Tests enforce package boundaries and protect against architectural drift, especially around shared utility packages.

## 5. Tech Stack

### 5.1 Languages and Runtime

- Python `>=3.13`
- CLI-first execution model (`python -m ...` scripts and package entrypoints)
- Local `.venv` workflow with `uv` as the package/runtime tool

### 5.2 Key Libraries

- `rapidfuzz`: fuzzy matching/scoring for statement verification and reference audit heuristics.
- `aiohttp`: async HTTP support for the NVIDIA inference runner.
- `openai` + `httpx`: OpenAI-compatible async client stack for OpenRouter/Z.AI runners.
- `python-dotenv`: environment loading for API credentials and runtime config.
- `pandas`: CSV filtering and sampling utilities.
- `kagglehub`: dataset access for metadata workflows.
- `pytest`: test execution.

### 5.3 Architectural Patterns in Use

- Stage-based batch pipeline: explicit `s01` to `s06` boundaries with stable artifact contracts.
- File-system message bus: disk artifacts are the integration surface between stages.
- Shared domain libraries: `latex_utils` and `llm_io` centralize parsing, normalization, discovery, and provider glue.
- Adapter-style provider runners: provider-specific inference frontends converge on a common `response` contract.
- Facade over subsystem: `resolve_statement_references.py` preserves the original CLI while delegating to `reference_resolution/*`.
- Sidecar audit/remediation lane: reference-audit generation and merge stages produce alternative improved outputs without mutating the main extraction path by default.
- Policy-driven behavior: parser and verifier strictness are controlled by explicit policy/config objects.
- Resumable and idempotent execution: skip-existing behavior, deterministic file ordering, and sibling output model directories support partial reruns and comparative experiments.
