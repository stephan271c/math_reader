# Architecture

## 1. System Overview

This repository implements an offline, file-based pipeline for extracting mathematical statements from arXiv papers and evaluating LLM output quality against source-derived ground truth.

At a high level, the system has two parallel tracks:

1. Gold extraction track (source TeX):
- Downloads arXiv source archives.
- Extracts theorem-like statements and links references directly from LaTeX.
- Produces canonical `statements.json` files in `data/*/<paper_id>/`.

2. LLM extraction track (OCR markdown):
- Processes OCR markdown chunks through one of several LLM providers.
- Parses/repairs/resolves model output into normalized JSON.
- Stores results under `processed_data/` and `processed_output/`.

The `statement_verifier` package compares both tracks with fuzzy matching and policy controls, then emits per-paper verification reports and aggregate analysis.

## 2. Core Components

### 2.1 Pipeline Stages (`scripts/pipeline`)

#### `s01_ingest`
- `select_open_license_math_papers.py`: scans arXiv metadata snapshot and filters open-license math papers.
- `sample_papers_csv.py`: deterministic sampling for dataset subsets.
- `download_arxiv_papers.py`: rate-limited, resumable downloader for PDF/source archives; stores papers in bucketed directories (`1-100`, `101-200`, ...).

#### `s02_tex_extract`
- `extract_statements_from_tex.py`: main gold extraction entrypoint.
- `latex_parser/*`: statement parsing, theorem-environment discovery, equation/bibliography/reference extraction, and reference linking.
- `source_archive_utils.py`: source archive detection/extraction and best-effort LaTeX compilation for AUX-derived label/bibliography mappings.
- `verify_extracted_statements.py`: consistency check between raw TeX parsable counts and saved `statements.json`.

#### `s03_ocr_prep`
- `split_ocr_markdown.py`: splits OCR markdown into bounded chunks while preserving theorem/proof logical blocks.
- `count_split_markdown.py`: utility counter for split artifacts.

#### `s04_llm_inference`
- `run_openrouter_inference.py`: async OpenAI-compatible runner with retries, rate-limit handling, and per-model output directories.
- `run_nvidia_inference.py`: async SSE-based NVIDIA runner with similar concurrency/retry behavior.
- `run_gemini_inference.py`: Gemini CLI runner.

#### `s05_postprocess`
- `parse_llm_response_json.py`: robust extraction of JSON response payloads from raw model output text/code fences.
- `repair_llm_outputs.py`: targeted re-query/merge workflow for likely truncated statements.
- `resolve_statement_references.py`: cross-part reference resolution and citation/equation enrichment.
- `migrate_llm_output_layout.py` and `convert_glm5_output_format.py`: format/layout migration utilities.

#### `s06_analysis`
- `run_verify_gold_set.py`: pipeline entrypoint into verifier CLI.
- `compare_llm_outputs.py`: LLM-vs-LLM comparison using verifier matching primitives.
- `analyze_reference_quality.py`, `policy_eval.py` (via package), token/report utilities.

### 2.2 Shared Library: `llm_io`

Cross-stage helpers for LLM artifact contracts:
- `model_paths.py`: model name sanitization + canonical `llm_output/<model>/...` path building.
- `discovery.py`: model-subdir-aware part-file and paper-id discovery.
- `payloads.py`: response text extraction + normalization of provider raw payloads.

### 2.3 Shared Library: `latex_utils`

Cross-cutting, pipeline-independent normalization/parsing helpers:
- `normalization.py`: canonical/verbatim label and type normalization.
- `reference_parsing.py`: absolute reference, equation label, and citation token parsing.
- `aliases.py`: type alias groups used by multiple stages.

This package is intentionally decoupled from `scripts.pipeline` (enforced by tests).

### 2.4 Verification Engine: `statement_verifier`

Reusable package for scoring and policy-driven matching:
- `cli.py`: command-line interface and runtime config.
- `io.py`: loads gold statements and candidate outputs from on-disk contracts.
- `normalize.py`: LaTeX/text normalization for fair comparison.
- `scoring.py`: RapidFuzz-based similarity and threshold checks.
- `match.py`: ordered matching with lookahead and optional second-pass reorder recovery.
- `recovery.py`: Hopcroft-Karp bipartite recovery for unmatched statements.
- `report.py` and `types.py`: structured reports, summary metrics, and dataclasses.
- `policy_eval.py`: multi-profile policy evaluation across dataset splits.
- `reference_analysis.py`: optional reference-level comparison between gold links and model-resolved links.

### 2.5 Test Suite (`tests/`)

Unit/integration tests cover:
- TeX extraction and reference linking edge cases.
- Markdown splitting correctness.
- Postprocessing parsers/repair logic.
- Verifier behavior, thresholds, and report generation.
- Import boundary policies (e.g., `latex_utils` must not depend on pipeline modules).

## 3. Data Flow & Interactions

### 3.1 End-to-End Flow

1. Metadata filtering and sampling:
- Input: arXiv metadata snapshot.
- Output: `math_papers_open_license.csv`, `math_papers_sample_1000.csv`.

2. Download and source staging:
- Input: sampled CSV.
- Output: `data/<bucket>/<paper_id>/` containing source archive (and optional PDF).

3. Gold extraction from TeX:
- Input: source archive.
- Processing: extract TeX, discover theorem environments, parse statements/proofs, compile AUX mappings, extract/link references.
- Output: `data/<bucket>/<paper_id>/statements.json` (gold statements + linked ref objects).

4. OCR prep and chunking:
- Input: OCR markdown under `processed_data/.../<paper_id>/`.
- Output: `split/*_part_*.md` chunk files.

5. LLM inference:
- Input: split markdown chunks + prompt.
- Output: raw per-chunk model JSON under `llm_output/<model>/`.

6. Postprocessing:
- Parse raw provider payloads into normalized `response` arrays.
- Optionally repair truncated outputs.
- Resolve references across parts and enrich semantic/equation linkage.

7. Verification and analysis:
- Input: gold `statements.json` + processed LLM outputs.
- Output: per-paper `verification_report.json` and aggregate analysis reports in `reports/`.

### 3.2 Primary On-Disk Contracts

- Gold statements: `data/*/<paper_id>/statements.json`
- OCR chunks: `processed_data/*/<paper>/<paper>/<paper>/split/*_part_*.md`
- Model output: `.../llm_output/<model>/*_part_*.json`
- Verification report: `.../llm_output/<model>/verification_report.json`
- Reference-aware report extension: top-level `reference_analysis` object with:
  - `enabled`, `status`, `reason`
  - aggregate mention metrics (`gold_total`, `found_total`, `missing_total`, `extra_total`, `recall`)
  - aggregate link metrics (`gold_link_total`, `correct_link_total`, `missing_link_total`, `extra_pred_link_total`, `link_recall`)
  - availability counters (`gold_mention_unavailable_total`, `gold_link_unavailable_total`)
  - breakdowns by `kind` and statement match result bucket
  - optional per-match `reference_comparison`

The architecture is storage-contract driven: each stage reads prior artifacts from disk and emits deterministic next-stage artifacts, enabling resume/retry and partial reruns.

### 3.3 Component Interactions

- `s02_tex_extract` and `s05_postprocess` share canonical reference parsing via `latex_utils`.
- `s04_llm_inference`, `s05_postprocess`, `s06_analysis`, and `statement_verifier` share LLM path/discovery/payload helpers via `llm_io`.
- `s06_analysis` tools reuse the same matcher and scoring logic from `statement_verifier` to avoid duplicated evaluation behavior.
- Reference analysis consumes `resolved_statements.json` from `s05_postprocess/resolve_statement_references.py`. It evaluates mention recovery separately from strict link correctness. Raw-label-only gold equation refs contribute to mention metrics but stay outside the link denominator. When the resolved artifact is unavailable, verifier degrades gracefully and marks reference metrics as unavailable without changing statement-level status.
- Inference runners are provider-specific frontends that emit raw JSON envelopes consumed and normalized by postprocessing stages.
- Tests enforce module boundaries and protect against architectural drift (e.g., forbidden legacy imports).

## 4. Tech Stack

### 4.1 Languages and Runtime

- Python `>=3.13`
- CLI-first execution model (`python -m ...` scripts and package entrypoints)

### 4.2 Key Libraries

- `rapidfuzz`: fuzzy matching/scoring for statement verification and repair heuristics.
- `aiohttp`: async HTTP for NVIDIA inference runner.
- `openai` + `httpx`: OpenAI-compatible async client for OpenRouter/Z.AI inference.
- `python-dotenv`: environment variable loading for API credentials/config.
- `pandas`: CSV sampling utilities.
- `kagglehub`: dataset access for source metadata workflows.
- `pytest`: test execution (plus `unittest`-style tests in tree).

### 4.3 Architectural Patterns in Use

- Stage-based batch pipeline: clear stage boundaries (`s01`...`s06`) with explicit artifact contracts.
- File-system message bus: disk artifacts are the integration surface between stages.
- Shared core domain library: `latex_utils` centralizes normalization/parsing primitives across stages.
- Adapter-like provider runners: `s04` scripts adapt different LLM APIs/CLIs into a common output contract.
- Policy-driven behavior: configurable strictness/reference policies in extraction and verification.
- Resumable/idempotent operations: skip-existing behavior, migration utilities, and deterministic ordering for reproducible reruns.
