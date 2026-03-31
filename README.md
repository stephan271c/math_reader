# arXiv Metadata Pipeline

## Snapshot Schema (`arxiv-metadata-oai-snapshot.json`)

| Attribute | Type | Description / Sample |
| :--- | :--- | :--- |
| `id` | `str` | Unique identifier (e.g., `2012.40001`) |
| `submitter` | `str` | Submitter name |
| `authors` | `str` | Raw authors string |
| `title` | `str` | Title of the paper |
| `comments` | `str` | Comments (pages, figures, etc.) |
| `journal-ref` | `str` | Journal reference |
| `doi` | `str` | Digital Object Identifier |
| `report-no` | `str` | Report number |
| `categories` | `str` | Categories (e.g., `hep-ph`) |
| `license` | `str` | License information (nullable) |
| `abstract` | `str` | Paper abstract |
| `versions` | `list` | Version history (`[{'version': 'v1', ...}]`) |
| `update_date` | `str` | Last update date (`YYYY-MM-DD`) |
| `authors_parsed` | `list` | Structured authors list (`[['Surname', 'Initials', ''], ...]`) |

## Pipeline Layout

- `scripts/pipeline/s01_ingest`: paper selection and download
- `scripts/pipeline/s02_tex_extract`: source `.tex` extraction + gold statement generation
- `scripts/pipeline/s03_ocr_prep`: OCR handoff contract + markdown splitting
- `scripts/pipeline/s04_llm_inference`: provider runners (OpenRouter/NVIDIA/Gemini)
- `scripts/pipeline/s05_postprocess`: parse/repair/resolve/migrate LLM outputs
- `scripts/pipeline/s06_analysis`: verification, comparison, reporting utilities
- `scripts/diagnostics`: one-off diagnostics and connectivity checks

## End-to-End Runbook

### 1) Ingest: Select + Sample + Download

```bash
source .venv/bin/activate
uv run python -m scripts.pipeline.s01_ingest.select_open_license_math_papers
uv run python -m scripts.pipeline.s01_ingest.sample_papers_csv
uv run python -m scripts.pipeline.s01_ingest.download_arxiv_papers math_papers_sample_1000.csv --data-dir data
```

### 2) TeX Extraction (gold statements from source)

Run extraction:

```bash
source .venv/bin/activate
uv run python -m scripts.pipeline.s02_tex_extract.extract_statements_from_tex --all --data-dir data --reference-profile gold
```

Useful variants:

```bash
source .venv/bin/activate
uv run python -m scripts.pipeline.s02_tex_extract.extract_statements_from_tex --all --data-dir data --reference-scope math
uv run python -m scripts.pipeline.s02_tex_extract.extract_statements_from_tex --all --data-dir data --reference-scope all
uv run python -m scripts.pipeline.s02_tex_extract.extract_statements_from_tex --all --data-dir data --reference-profile legacy
```

Verify extracted statement counts against source environments:

```bash
source .venv/bin/activate
uv run python -m scripts.pipeline.s02_tex_extract.verify_extracted_statements --all --data-dir data
```

### 3) OCR Handoff + Markdown Split

OCR is external to this repository. Contract is documented in:

- `scripts/pipeline/s03_ocr_prep/OCR_HANDOFF.md`

After OCR markdown files are produced, split them into <=30k chunks:

```bash
source .venv/bin/activate
uv run python -m scripts.pipeline.s03_ocr_prep.split_ocr_markdown processed_data/1-100
```

### 4) LLM Inference

OpenRouter-compatible runner:

```bash
source .venv/bin/activate
uv run python -m scripts.pipeline.s04_llm_inference.run_openrouter_inference processed_data/1-100 --prompt extract_statements.md
```

NVIDIA runner:

```bash
source .venv/bin/activate
uv run python -m scripts.pipeline.s04_llm_inference.run_nvidia_inference processed_data/1-100 --prompt extract_statements.md
```

Gemini CLI runner:

```bash
source .venv/bin/activate
uv run python -m scripts.pipeline.s04_llm_inference.run_gemini_inference processed_data/1-100
```

### 5) Postprocess LLM Output

Parse raw model payloads into normalized JSON (supports `llm_output/<model>/*_part_*.json`):

```bash
source .venv/bin/activate
uv run python -m scripts.pipeline.s05_postprocess.parse_llm_response_json processed_data/1-100
```


Resolve references across part files for one paper/model directory:

```bash
source .venv/bin/activate
uv run python -m scripts.pipeline.s05_postprocess.resolve_statement_references \
  --input processed_output/1-100/<paper>/<paper>/<paper>/llm_output/<model>
```

Optional migration/format utilities:

```bash
source .venv/bin/activate
uv run python -m scripts.pipeline.s05_postprocess.migrate_llm_output_layout --dry-run
uv run python -m scripts.pipeline.s05_postprocess.convert_glm5_output_format --dry-run
```

### 6) Analysis + Verification

Verify against gold set (policy settings):

```bash
source .venv/bin/activate
UV_CACHE_DIR=/tmp/uv-cache uv run python -m backend.statement_verifier \
  --all \
  --data-dir data/1-100 \
  --processed-dir processed_output/1-100 \
  --accept-covered \
  --reorder-recovery \
  --min-partial 75
```

Enable reference-aware analysis (uses `<model>/resolved_statements.json` produced by stage `s05`):

```bash
source .venv/bin/activate
UV_CACHE_DIR=/tmp/uv-cache uv run python -m backend.statement_verifier \
  --all \
  --data-dir data/1-100 \
  --processed-dir processed_output/1-100 \
  --model GLM-5 \
  --reference-analysis
```

Notes:
- Reference analysis is additive: statement pass/fail behavior is unchanged.
- If `resolved_statements.json` is missing/unparseable (or multiple model dirs are scanned without `--model`), verification still runs and `reference_analysis.status` is set to `unavailable` with a reason.
- Override resolved filename with `--resolved-report-name <name>.json` when needed.

Equivalent helper:

```bash
./scripts/pipeline/s06_analysis/run_verify_gold_set_1_100.sh
```

Generate policy evaluation report:

```bash
source .venv/bin/activate
UV_CACHE_DIR=/tmp/uv-cache uv run python -m backend.statement_verifier.policy_eval \
  --data-dir data/1-100 \
  --processed-dir processed_output/1-100 \
  --output-json reports/backend/statement_verifier/1-100/policy_evaluation.json
```

Other analysis scripts:

```bash
source .venv/bin/activate
uv run python -m scripts.pipeline.s06_analysis.analyze_reference_quality --data-dir data
uv run python -m scripts.pipeline.s06_analysis.analyze_resolved_reference_mismatches --processed-dir processed_output --model GLM-5
uv run python -m scripts.pipeline.s06_analysis.compare_llm_outputs --llm1 GLM-4.7 --llm2 kimi-2.5 --all --processed-dir processed_data/1-100
uv run python -m scripts.pipeline.s06_analysis.migrate_gold_proof_schema --data-dir data/1-100 --dry-run --rewrite-content --ensure-statement
```

## `statements.json` Output Schema

Top-level fields include `paper_id`, `source_files` (basename list), and `source_files_rel` (path-from-source-root list).

Each statement entry contains:

- `type`, `label`, `source_file`, `source_file_rel`, `line_number`
- `statement`: canonical statement text (proof removed)
- `proof`: extracted proof text or `null`
- `content`: legacy alias, equal to `statement`

Each `references[]` entry may contain:

- `resolution_status`: `linked`, `unlinked`, or `out_of_scope`
- `ref_scope`: `math` or `non_math`
- `out_of_scope_reason`: `figure`, `table`, `section`, `item`, or `null`
- `confidence_tier`: `high`, `medium`, `low` (textual absolute refs)


---
for the references:
```bash
source .venv/bin/activate
uv run python -m scripts.pipeline.s04_llm_inference.run_openrouter_reference_audit \
  processed_output/401-500 \
  --prompt extract_ref_prompt.md

```
