# Document Alignment

This package exposes two application entry points over persisted page-sharded
selection alignment. Import the capability a caller needs; there is no package
facade or mixed service.

- `AlignmentIndexReader` in `reader.py` classifies requested coverage as current,
  stale, or missing; validates current rows; constructs typed
  `SelectionAlignmentIndex` values; and returns lightweight page summaries.
- `AlignmentIndexRebuilder` in `rebuild.py` rebuilds from an admitted source or a
  document repair lookup while preserving generation/OCR fences, bounded threaded
  production, batched writes, atomic replacement, and caller-selected commit
  ownership.
- `sources.py` holds the shared immutable build/read source contracts.

OCR publication and rebuild:

```text
published OCR revision -> admitted AlignmentPageBuildSource
  -> generation + OCR-revision fences -> bounded page producer
  -> nested transaction + streamed replacement -> commit or caller transaction
```

Current alignment read and selection resolution:

```text
AlignmentReadSource + requested pages -> coverage/currentness classification
  -> current-row hydration -> typed SelectionAlignmentIndex
  -> SelectionResolutionService -> resolved Markdown selection
```

The CPU-heavy shard builder and selection algorithms remain under
`doc_processing.selection`; this package owns application orchestration and
persistence currentness policy only.
