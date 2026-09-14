# TeX Source Processing

This package turns a TeX source archive or directory into an immutable graph of
statements, proofs, references, and display projections. It is
production-neutral: callers provide local source and optional compilation
enrichment, and receive typed facts without application or research-corpus
identities.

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
- `compile_plan.py` selects engines from arXiv metadata, editor directives, and
  recognizable source requirements. `aux_compiler.py` ranks declared roots or
  complete documents using the static selector's scoring rules. Its immutable
  result retains only useful label-number mappings,
  bibliography markers, recorder-selected source inputs, and warning codes.
- `synctex.py` optionally performs one bounded non-draft pass in a private copy
  of the selected source tree, queries statement and proof source spans, and
  returns only compact zero-based page hints before deleting its artifacts.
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
  -> optional bounded SyncTeX page queries for prepared source spans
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
- Use `prepare_tex_directory()` followed by `finalize_tex_analysis()` when
  structural facts must be cached or compilation enrichment retried separately.
- Use `materialize_source_archive()` or `select_source_graph()` directly only
  when the caller specifically owns the following extraction stages.

`app.ingestion.tex_source.extract_document_tex()` is the production adapter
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
  Generated/editor backup sources remain excluded unless a validated recorder
  trace includes one.
- Recorder events are bounded by file size, event count, line size, path length,
  and depth. Only regular files present in the copied source snapshot can enter
  the public graph; system inputs and non-source compiler artifacts are filtered.
  Recorder inputs are accepted only from one validated root and archive-local
  source snapshot.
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
- Compilation enrichment is optional. Valid recorder inputs guide the source
  graph, while AUX mappings directly enrich author-visible numbers and
  bibliography markers. Missing or unusable outputs leave the deterministic
  static extraction intact.
- `00README.json` supplies ordered top-level files, ignored files, and the
  compiler. An invalid declared root does not authorize compiling another file.
  Supported engines are pdfLaTeX, LuaLaTeX, XeLaTeX, and LaTeX (DVI AUX only).
  TeX Live version declarations do not provision historical installations.
- Without declared roots, conventional main filenames and document commands
  identify likely entry points. A main file may import its document class from
  a preamble; the presence of `\documentclass` alone does not outrank it.
- Both local and host compilation run from the archive root, with artifacts
  retained beside the selected main file using `-output-directory` when nested.
  SyncTeX recorder spellings and queries use the same working directory.
- Without an explicit engine, source requirements can select LuaLaTeX/XeLaTeX
  before launch; otherwise a bounded pdfLaTeX/LuaLaTeX fallback remains.
  Missing inputs do not trigger another engine for that root. Timeouts and
  unclassified failures can still try another compatible engine. A successful
  process with an unusable recorder does not rerun the same root with another
  engine. A fixed engine may run once more when a failed pass produces useful
  changed AUX data and explicitly requests a rerun. Partial AUX mappings remain
  useful when compilation fails.
- Host protocol version 2 carries the same fixed commands and bounded missing-
  input/rerun diagnostic codes. Restart the host agent with the updated backend;
  version 1 agents are rejected because their compiler and SyncTeX working
  directories follow the old convention. Compiler logs stay on the host.
- SyncTeX pages are bounded search hints, never admission authority. Statements
  and proofs retain only sorted zero-based page tuples; reconciliation first
  searches OCR page neighborhoods intersected with source-order bounds, then
  falls back to the existing monotonic search.
- The local AUX runner is for caller-authorized trusted source. Its limits,
  environment scrubbing, and `-no-shell-escape` posture are not a hostile-code
  sandbox and do not isolate host filesystem or network access. The optional
  SyncTeX pass uses the same trust boundary and deletes its temporary PDF and
  SyncTeX artifacts before returning.
