# OCR Providers

This package adapts external OCR runtimes to the canonical input expected by
document ingestion. It owns provider selection, readiness/execution boundaries,
and raw-output admission for GLM-OCR and MinerU.

It does not persist OCR artifacts, update document state, or build alignment
pages; `app.ingestion.ocr.DocumentOcrService` owns that orchestration. User
preference storage and boot-preference validation live in
`app.settings.application_preferences`,
while canonical OCR block/content types live under `doc_processing.layout`.

## Structure

- `contracts.py`: the provider-neutral `OcrProvider` protocol plus canonical
  result and unavailable-provider types.
- `composition.py`: task-time construction through `build_boot_ocr_provider`,
  using the immutable process boot preference and captured MinerU readiness.
- `glm.py`: GLM-OCR SDK adapter, temporary PDF handling, response sanitization,
  and conversion to `CanonicalOcrContent`.
- `glm_runtime.py`: local API readiness probes and optional Docker image/container
  lifecycle management for the self-hosted GLM runtime.
- `mineru.py`: MinerU provider and strict admission of paired Markdown and v2
  content-list output into canonical text, formula, and table blocks.
- `mineru_runtime.py`: executable discovery, process-scoped readiness state,
  bounded CLI execution/cleanup, and exact output-tree loading.

`build_boot_ocr_provider` is the application composition entry point. Concrete
providers are useful adapter boundaries, but ingestion code should depend on
`OcrProvider` and `OcrParseResult` rather than provider-specific response types.

## How it works

```text
launcher boot preference
        |
        +-- glmocr -> GlmOcrProvider -> API probe / optional Docker -> SDK parse
        |
        `-- mineru -> captured executable readiness -> CLI runner -> v2 admission
                                                              |
                                                              v
                                         OcrParseResult(CanonicalOcrContent)
```

At worker boot, MinerU executable discovery is captured once in
`MineruProcessState` as an available or unavailable typed outcome. At task time,
composition reads the process boot preference: GLM is constructed with its
runtime manager, while MinerU uses the captured executable or an unavailable
provider that fails consistently at readiness.

`DocumentOcrService` calls `ensure_ready`, then `parse_pdf`. GLM writes the input
to an isolated temporary file and runs its synchronous SDK in a worker thread.
MinerU launches one process group, reads only the expected Markdown and
`source_content_list_v2.json` artifacts, and cleans the temporary job directory.
Both adapters return canonical content through the provider-neutral parse-result
boundary. That boundary applies the shared OCR math-whitespace policy to Markdown
and matching block text before persistence. Persisted OCR Markdown is therefore
the sole normalized offset authority for alignment, extraction, statements, and
RAG; provider adapters do not own separate normalization policies.

## Usage

Pipeline tasks call `build_boot_ocr_provider(settings,
mineru_process_state=...)` and inject its result into `DocumentOcrService`.
Tests and other isolated callers may instead inject any implementation of
`OcrProvider`; they do not need to import either optional provider adapter.

## Key invariants

- Provider choice is fixed for the process lifetime. Composition never falls
  back from the selected provider to the other provider.
- Optional SDK/runtime imports stay at concrete adapter branches so using one
  provider does not require importing the other provider's dependencies.
- Every successful parse returns admitted `CanonicalOcrContent`; raw SDK or CLI
  payloads must not escape into persistence or downstream alignment.
- MinerU v2 geometry is retained only for supported bodies whose text can be
  matched monotonically in normalized Markdown. Unknown or malformed used data
  fails admission rather than being guessed or silently reshaped.
- MinerU process timeout and cancellation settle the launched process group
  before returning, with SIGTERM and SIGKILL bounded by the task-limit margin.
- MinerU command output may contain document text or credentials, so failures
  expose sanitized status/reason fields instead of raw output in logs or
  diagnostics.
- GLM temporary input is removed when its SDK call exits. MinerU job directories
  are removed after child settlement, including on failure, timeout, or
  cancellation.
