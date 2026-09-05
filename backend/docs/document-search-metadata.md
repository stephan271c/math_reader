# Document search metadata

The Documents-tab search covers project document titles, original filenames,
arXiv identifiers, and terms/concepts extracted from the first coarse OCR chunk.
It does not search the complete document body. Ordinary words are AND-connected
prefixes (`category theo` matches both `category:*` and `theo:*`), without typo
or interior-substring matching. Exact normalized titles rank first. Empty input
lists recent project documents; search has independent cursor pagination.

OCR completion publishes a separate metadata task alongside statement extraction.
The same captured extraction model, protocol, reasoning controls, and chunk limit
govern both tasks. Metadata failures do not fail OCR, statements, or RAG. The
document-owned metadata row retains the structured title, key terms, concepts,
source generation/revision, source/chunk hashes, prompt identifier, and secret-free
extraction reference. OCR replacement invalidates the previous metadata. Filename
or generated display names may become extracted titles; arXiv and explicit user
titles remain authoritative. Original names remain searchable.

The existing clean-install schema policy applies: the changes are folded into
`0001_current_schema`. An incompatible development database must be recreated using
the repository's normal schema setup; this is not an in-place upgrade migration.

## Retry

Metadata retries automatically in the background when the document worker starts.
Each startup considers at most 50 existing pending, interrupted, or failed attempts,
oldest first, using their original captured extraction settings and current OCR.
An interrupted attempt can restart immediately even if its previous lease has not
expired. Work started or completed since this startup is left alone, and replacing
the attempt ID prevents old deliveries/completions from publishing over the retry.
The pass does not backfill untouched documents, regenerate successful metadata, or
reschedule itself. Excess work waits for a later startup or the bounded maintenance
command below. Missing configuration and per-document failures are logged; the
existing title and filename remain usable. Provider request retries still apply
within each attempt. There is no metadata retry button in the Documents UI.

For explicit maintenance,
`POST /api/v1/documents/{document_id}/metadata/retry` returns an empty `202` and
reuses the retained extraction reference. It does not rerun OCR, statements, or
embeddings. Current successful results and live attempts are no-ops. Failed work,
or abandoned work after its bounded lease expires, can be queued again. Missing
OCR or a missing/invalid captured reference returns `409`; broker rejection returns
`503` while recording the metadata failure independently.

## Bounded backfill

Run from `backend/` with the project environment. Inspect up to 50 eligible
documents without publishing work:

```sh
source .venv/bin/activate
uv run python -m scripts.backfill_document_metadata --limit 50
```

Explicitly enqueue that bounded work:

```sh
uv run python -m scripts.backfill_document_metadata --limit 50 --enqueue
```

Each invocation reports `eligible`, `queued`, `skipped`, `failed`, reason counts,
and `next_after`. Pass the returned cursor as `--after <UUID>` to inspect the next
page. `--project-id <UUID>` restricts scope. The maximum page size is 500. Repeated
runs exclude current successful results and do not supersede live attempts.
`--regenerate` explicitly includes successful metadata for regeneration.

Records without a usable captured reference are reported as
`missing_usable_captured_config`, not silently assigned a model. To explicitly
admit the application's existing statement-extraction selection for those records:

```sh
uv run python -m scripts.backfill_document_metadata --limit 50 \
  --admit-current-config --chunk-limit 10000 --enqueue
```

`--chunk-limit` applies only to newly admitted references; captured references keep
their original limit. If omitted, admission uses the configured extraction limit.
If no extraction selection is configured, the command reports
`extraction_settings_not_configured`. Unusable provider connections or model routes
are reported as failures, and workers resolve credentials at execution time. No
credentials or OCR text enter queue messages or command reports. Backfill requires
the configured database, broker, workers, and provider connectivity when enqueuing;
it reuses the ordinary metadata task and never reruns OCR or embeddings.
