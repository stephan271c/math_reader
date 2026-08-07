# LaTeX Syntax Scanners

This package provides conservative, offset-preserving scans over TeX source for
the extraction pipeline. It recognizes enough surface syntax to identify
comments, definitions, math, protected regions, and selected environments
without expanding arbitrary macros or attempting to implement TeX.

The resulting syntax facts support statement and equation extraction as well
as display projection. Semantic classification, alias normalization, proof
ownership, reference resolution, and rendered output belong to neighboring
`statements`, `latex_parser`, `reference_linking`, and projection modules.

## Structure

- `environments.py`: builds the shared `LatexDocumentScan` and returns matched
  environment and body spans for caller-selected environment names. This is the
  main structural entry point.
- `math_spans.py`: recognizes equation-like environments, delimited math, and
  verbatim-like protected environments. `collect_latex_math_spans()` is the
  standalone entry point when a full document scan is unnecessary.
- `definitions.py`: finds common LaTeX and TeX macro/environment definitions so
  their contents can remain opaque; it also exposes limited macro body facts
  used by structure normalization and display projection.
- `comments.py`: identifies unescaped `%` comments and provides `CommentIndex`
  for repeated position queries without changing source coordinates.
- `groups.py`: contains the small command-name and balanced-group readers used
  by the higher-level scanners.
- `spans.py`: centralizes merging, overlap checks, masking, and other operations
  on source spans.

## How it works

`scan_latex_document()` processes a source string in layers:

1. Index comments in the original text.
2. Collect definition and protected-environment spans that should not be
   interpreted as document content.
3. Collect equation-environment and delimited-math spans, rejecting a
   suspicious multiline delimiter match when it crosses a real structural
   environment token.
4. Match requested `\begin{...}` and `\end{...}` pairs outside the ignored
   regions, including nested occurrences of the same environment.
5. Return those environments together with reusable definition, math,
   protected, blocked, and comment indexes.

The extraction orchestrator creates one scan per normalized reachable TeX file
and passes it to statement and equation parsers. Those consumers filter the
same environment list for their own purposes instead of rescanning the file.
Display projection also uses these primitives when it needs bounded structural
information for a source fragment.

## Usage

Import the concrete module that owns the needed operation; the package
`__init__.py` does not re-export an aggregate API. Use
`scan_latex_document(text, environment_names)` when multiple consumers need a
shared structural index. Use the narrower `collect_latex_*` functions,
`CommentIndex`, group readers, or span helpers for focused scans.

Callers may provide comment predicates and ignored spans to lower-level math
scanners when they already hold those indexes. These inputs and all returned
offsets refer to the exact string being scanned, so a scan over normalized TeX
must be paired with the normalization layer's boundary map before publishing
raw-source locations.

## Key invariants

- Every span is a zero-based, half-open `(start, end)` character range into the
  original input string; masking preserves newlines and overall string length.
- Comment, escape, definition, and protected-region checks take precedence over
  apparent math or environment tokens inside those regions.
- Caller-selected environment names retain their spelling and are matched
  case-sensitively; requesting an unstarred name also enables its starred form.
  The specialized equation and protected-environment scanners are
  case-insensitive.
- Scanning is intentionally best-effort. Unbalanced groups, unmatched
  environments, unsupported definitions, and ambiguous TeX are skipped or kept
  opaque rather than repaired or expanded.
- The scanners expose syntax facts only. Consumers decide which environments
  are statements, which labels are targets, and how extracted content should
  be rendered or linked.
