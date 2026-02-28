# Schema of arxiv-metadata-oai-snapshot.json 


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


First we ran the `extract_math_papers.py` to get a list of CC papers. then we sampled 1000 of them. then we have a script to extract pdf and soruce.


# How to download arxiv papers

## Verify Gold Set (1-100)

Standard policy command (balanced + accept covered + reorder recovery + `min_partial=75`):

```bash
source .venv/bin/activate
UV_CACHE_DIR=/tmp/uv-cache uv run python -m verify_gold_set \
  --all \
  --data-dir data/1-100 \
  --processed-dir processed_output/1-100 \
  --accept-covered \
  --reorder-recovery \
  --min-partial 75
```

Equivalent helper script:

```bash
./scripts/verify_gold_set_1_100.sh
```

Baseline command (balanced defaults):

```bash
source .venv/bin/activate
UV_CACHE_DIR=/tmp/uv-cache uv run python -m verify_gold_set \
  --all \
  --data-dir data/1-100 \
  --processed-dir processed_output/1-100
```

Generate baseline vs policy summaries and residual-failure report:

```bash
source .venv/bin/activate
UV_CACHE_DIR=/tmp/uv-cache uv run python -m verify_gold_set.policy_eval \
  --data-dir data/1-100 \
  --processed-dir processed_output/1-100 \
  --output-json reports/verify_gold_set/1-100/policy_evaluation.json
```

## statements.json output schema

`extract_statements.py` writes these fields for each entry:

- `type`, `label`, `source_file`, `line_number`
- `statement`: canonical statement text (proof removed)
- `proof`: extracted proof text or `null`
- `content`: legacy compatibility alias, always equal to `statement`

Each `references[]` entry also includes resolution metadata:

- `resolution_status`: `linked`, `unlinked`, or `out_of_scope`
- `ref_scope`: `math` or `non_math`
- `out_of_scope_reason`: `figure`, `table`, `section`, `item`, or `null`

## Precision Profiles for Reference Extraction

LaTeX aux extraction assumes a full TeX install is available:

```bash
sudo apt install texlive-full
```

Run the precision-first (gold) profile:

```bash
source .venv/bin/activate
python -m scripts.extract_statements --all --data-dir data --reference-profile gold
```

Resolve math-only references (default behavior):

```bash
source .venv/bin/activate
python -m scripts.extract_statements --all --data-dir data --reference-scope math
```

Resolve non-math refs (figure/table/section/item) into `ref_objects` too:

```bash
source .venv/bin/activate
python -m scripts.extract_statements --all --data-dir data --reference-scope all
```

Run legacy-compatible reference parsing:

```bash
source .venv/bin/activate
python -m scripts.extract_statements --all --data-dir data --reference-profile legacy
```

Quality summary for generated `statements.json`:

```bash
source .venv/bin/activate
python scripts/analyze_reference_quality.py --data-dir data
```

## Migrate existing gold files

Backfill existing files to the same schema (dry-run first):

```bash
source .venv/bin/activate
UV_CACHE_DIR=/tmp/uv-cache uv run python scripts/migrate_gold_proofs.py \
  --data-dir data/1-100 \
  --dry-run \
  --rewrite-content \
  --ensure-statement
```

Write changes in place:

```bash
source .venv/bin/activate
UV_CACHE_DIR=/tmp/uv-cache uv run python scripts/migrate_gold_proofs.py \
  --data-dir data/1-100 \
  --no-dry-run \
  --rewrite-content \
  --ensure-statement
```
