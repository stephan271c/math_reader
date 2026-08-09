# TeX Source Processing

This package turns a TeX source archive or directory into an immutable graph of
statements, proofs, references, and display projections. It is
production-neutral: callers provide local source and optional AUX compilation,
and receive typed facts without application or research-corpus identities.

The application ingestion layer owns source authorization, caching, threading,
cancellation handoff, observability, and OCR/LLM reconciliation. This package
owns materialization, source traversal, extraction, and contract validation.

## Structure

- `contracts.py` and `__init__.py` define and export the supported archive,
  source-graph, AUX, statement, proof, reference, and projection contracts.
- `archive.py` materializes magic-detected tar, gzip, or plain-TeX payloads into
  a bounded workspace. Plain TeX may place a supported structural marker beyond
  the initial format-detection prefix; the complete size-bounded payload is
  checked before it is rejected. `source_graph.py` records dependency-expanded
  source order.
- `extraction.py` is the main orchestrator. It separates stable source analysis
  from optional AUX-dependent finalization and assembles the canonical
  `TexExtractionResult`.
- `aux_compiler.py` runs the bounded local `pdflatex`/`lualatex` fallback
  workflow. Its immutable result binds execution, the selected attempt,
  recorder inputs, optional SyncTeX availability, label-number evidence, and
  bibliography markers.
- `display_projection.py` builds one `rendered`, `best_effort`, or `abstained`
  projection per statement. `rendered_text.py` separately derives conservative
  reference-substituted text for downstream identity matching.
- `latex_utils/` performs source-aware scans and discovery; `latex_parser/`
  emits structural facts; `reference_linking/` builds the target index and
  resolves mentions. See their READMEs for the detailed parser boundaries.

## How it works

The archive entry point follows this flow:

```text
source payload
  -> bounded materialization
  -> optional bounded compilation with recorder output
  -> compiler-guided root/occurrence graph or static fallback
  -> stable structural preparation
  -> canonical statements, proofs, references, and display projections
  -> TexExtractionResult
```

A valid bounded recorder trace supplies the root and archive-local input
occurrences. The source parser still owns theorem discovery, spans, proof
ownership, references, and display semantics. If compilation or recorder
validation fails, extraction keeps a useful deterministic static graph.

`prepare_tex_directory()` reads each admitted source, builds the source graph,
normalizes only the structure needed for recognition, and records parser facts
with raw-source coordinates. Its `PreparedTexAnalysis` is independent of the
temporary workspace.

`finalize_tex_analysis()` applies one typed `TexCompilationArtifacts`, resolves
proof ownership and references, validates the semantic graph, and attaches
display projections before source text is discarded. Missing or failed AUX
enrichment does not discard structural TeX facts.

## Usage

- Use `extract_tex_source(archive_path, workspace, ...)` for a complete archive
  workflow and `extract_tex_directory(source_root, ...)` for an already
  materialized tree.
- Use `prepare_tex_source()` / `prepare_tex_directory()` followed by
  `finalize_tex_directory()` or `finalize_tex_analysis()` when structural facts
  must be cached or AUX compilation retried separately.
- Use `materialize_source_archive()` or `select_source_graph()` directly only
  when the caller specifically owns the following extraction stages.

`app.ingestion.tex_source.load_document_tex_result()` is the production adapter
for persisted arXiv source. Downstream reconciliation consumes
`TexExtractionResult` and the rendered projection rather than reparsing source.

## Key invariants

- Public paths are canonical POSIX paths relative to the supplied source root.
  Temporary and host-absolute paths never cross the prepared or final contract.
- Raw character spans are zero-based and half-open; line numbers are one-based.
  `TexDocumentPosition` adds include-expanded order and occurrence identity
  without replacing raw source coordinates.
- Root selection and dependency traversal are deterministic. The literal subset
  follows `\input`, `\include`, `\subfile`, `\import`, `\subimport`, and
  archive-local `\usepackage`/`\RequirePackage` dependencies. Reachable `.tex`,
  `.ltx`, and `.sty` files may contribute structure. An extensionless file is
  admitted only when a literal dependency names it; unrelated extensionless
  archive members are never scanned as TeX.
- Repeated dependencies create distinct document occurrences. Literal paths
  remain archive-local and cycle-safe. Missing, unsafe, macro-computed,
  symlinked, malformed, and recognized-but-unsupported dependencies are
  diagnosed without path expansion, host TeX lookup, or macro evaluation.
  Generated/editor backup sources remain excluded unless the selected compiler
  attempt actually opened one.
- Recorder events are bounded by file size, event count, line size, path length,
  and depth. Only regular files present in the copied source snapshot can enter
  the public graph; system inputs and non-source compiler artifacts are filtered.
  Recorder and SyncTeX provenance is bound to the exact root, engine, and attempt.
- Static conditional analysis prunes only literal branches proven inactive.
  Dynamic TeX primitives and `\newif` declarations produce uncertainty without
  deleting the rest of a file; unrelated commands merely beginning with `if`
  are ordinary control words.
- Archive materialization requires an empty destination and enforces compressed,
  expanded, per-file, count, depth, path, and ratio limits. Traversal paths,
  links, and non-regular members fail closed and partial output is cleaned up.
- Available and partial results carry a selected root, source hash, and a
  self-consistent semantic graph. Unavailable or invalid results carry no
  hidden graph, source identity, or AUX mappings.
- Statement, proof, mention, and target IDs are unique. Proof owners and
  reference edges must name objects in the same result; each linked mention has
  exactly one canonical target.
- Compilation is optional evidence. A valid successful recorder trace is source
  graph authority; AUX mappings remain separately qualified evidence.
  Compilation failure, timeout, cancellation, invalid trace, or unavailable
  tools remain typed outcomes so static parsing can continue.
- The local AUX runner is for caller-authorized trusted source. Its limits,
  environment scrubbing, and `-no-shell-escape` posture are not a hostile-code
  sandbox and do not isolate host filesystem or network access.
