# OCR Handoff Contract

This repository does **not** run OCR. OCR is executed by an external script/service.

## Input Expected by OCR

- PDF files at:
  - `data/<bucket>/<paper_id>/<paper_id>.pdf`

Example:

- `data/1-100/2012.40007/2012.40007.pdf`

## Output Expected from OCR

For each paper, OCR should write a markdown file into the matching processed tree:

- `processed_data/<bucket>/<paper_id>/<paper_id>.md`

Example:

- `processed_data/1-100/2012.40007/2012.40007.md`

## Naming Requirements Before Split Step

- Markdown filename must exactly match paper id: `<paper_id>.md`
- Paper directory name must exactly match paper id: `<paper_id>`
- Bucket folder must match the dataset split grouping: `1-100`, `101-200`, etc.

## Next Step in This Repo

After OCR output is present, run:

```bash
source .venv/bin/activate
uv run python -m doc_processing.research_pipeline.s03_ocr_prep.split_ocr_markdown ../processed_data/<bucket-or-root>
```

This creates split chunks in:

- `../processed_data/<bucket>/<paper_id>/split/<paper_id>_part_###.md`
