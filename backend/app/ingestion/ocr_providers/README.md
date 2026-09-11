# OCR Providers

This package adapts external OCR runtimes to the canonical input expected by
document ingestion. It owns provider selection, readiness/execution boundaries,
and best-effort raw-output conversion for GLM-OCR and MinerU.

It does not persist OCR artifacts, update document state, or build alignment
pages; `app.ingestion.ocr.DocumentOcrService` owns that orchestration. User
preference storage and boot-preference validation live in
`app.settings.application_preferences`,
while canonical OCR block/content types live under `doc_processing.layout`.

## Structure

- `contracts.py`: the provider-neutral `OcrProvider` protocol plus raw and canonical
  results and unavailable-provider types.
- `composition.py`: task-time construction through `build_boot_ocr_provider`,
  using the immutable process boot preference.
- `glm.py`: GLM-OCR SDK adapter, temporary PDF handling, response sanitization,
  and conversion to `CanonicalOcrContent`.
- `glm_runtime.py`: local API readiness probes and optional Docker image/container
  lifecycle management for the self-hosted GLM runtime.
- `mineru.py`: MinerU provider and best-effort conversion of paired Markdown and v2
  content-list output into canonical text, formula, and table blocks.
- `mineru_runtime.py`: per-job executable discovery, bounded CLI execution/cleanup,
  and exact output-tree loading.

`build_boot_ocr_provider` is the application composition entry point. Concrete
providers are useful adapter boundaries, but ingestion code should depend on
`OcrProvider` and `OcrParseResult` rather than provider-specific response types.

## How it works

```text
launcher boot preference
        |
        +-- glmocr -> GlmOcrProvider -> API probe / optional Docker -> SDK parse
        |
        `-- mineru -> per-job executable discovery -> CLI runner -> v2 admission
                                                              |
                                                              v
                                         OcrParseResult(CanonicalOcrContent)
```

At worker boot, the provider preference is captured, but MinerU is neither
launched nor version-probed. Every OCR attempt resolves the configured executable
(or supported installation-directory layout / PATH) and runs the real command.
The first executable candidate is authoritative; an execution failure never
silently selects another installation. Retry submits the same job flow again,
so repaired or newly installed executables can work without restarting workers.

In host-agent mode, the worker submits each job regardless of its boot capability
snapshot. The agent resolves MinerU for each request as well. Its capability
response reports filesystem discovery only, with an unknown (`null`) version;
it does not guarantee that the next OCR execution will succeed.

`DocumentOcrService` first checks for a saved raw response for the same provider
and source PDF SHA-256. On a miss it calls `ensure_ready`, then `parse_pdf`, and
commits the unmodified Markdown and structured response to the document artifact.
Only then does it call `normalize`. Retries reuse the saved response without
starting the runtime. Empty Markdown responses are retained for diagnosis but do
not suppress a fresh OCR attempt. Raw responses follow document deletion and are
loaded only for OCR recovery; normal document reads omit them.

GLM writes the input to an isolated temporary file and runs its synchronous SDK
in a worker thread. MinerU launches one process group and reads its paired
Markdown and `source_content_list_v2.json` artifacts. Both adapters retain usable
Markdown when geometry is malformed, unsupported, or cannot be matched. Valid
blocks remain available; unusable blocks produce content-free warnings and do
not supply coordinates. Text-only OCR is valid. Unknown provider metadata stays
in the raw response for future conversion improvements.

The provider-neutral parse-result boundary applies the shared OCR math-whitespace
policy to Markdown and matching block text before canonical persistence. This
normalized Markdown remains the offset authority for alignment, extraction,
statements, and RAG. The raw response is kept separately and never interpreted
as canonical geometry.

GLM readiness checks `/health` and requires `glm-ocr` in `/v1/models`. A server
advertising only other models fails immediately. While waiting for a managed
container to become ready, Docker states `exited`/`dead` or `OOMKilled` stop the
wait with a runtime error. Ordinary startup and restarts can continue within the
existing startup timeout; unmanaged services are never inspected through Docker.
Every attempt checks current state again. The ingestion path skips the app's
generation probe; the SDK's preflight and timeout settings remain unchanged.

## Usage

Pipeline tasks call `build_boot_ocr_provider(settings)` and inject its result into
`DocumentOcrService`.
Tests and other isolated callers may instead inject any implementation of
`OcrProvider`; they do not need to import either optional provider adapter.

## Key invariants

- Provider choice is fixed for the process lifetime. Composition never falls
  back from the selected provider to the other provider.
- Optional SDK/runtime imports stay at concrete adapter branches so using one
  provider does not require importing the other provider's dependencies.
- `parse_pdf` returns `OcrRawResult`; `normalize` returns `OcrParseResult` with
  canonical content. Raw responses are checkpointed before conversion and are
  never supplied directly to downstream alignment.
- MinerU v2 geometry is retained only for supported bodies whose text can be
  matched monotonically in normalized Markdown. Unmatched or invalid geometry
  is omitted with warnings while the full Markdown and raw response are retained.
- MinerU process timeout and cancellation settle the launched process group
  before returning, with SIGTERM and SIGKILL bounded by the task-limit margin.
- MinerU command output may contain document text or credentials, so failures
  expose sanitized status/reason fields instead of raw output in logs or
  diagnostics.
- GLM temporary input is removed when its SDK call exits. MinerU job directories
  are removed after child settlement, including on failure, timeout, or
  cancellation.
