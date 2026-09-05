# PDF Chat Tools

This package owns model-visible discovery and reading tools. It returns compact
model content and separate source artifacts for citations, PDF navigation, and
external article cards. Ingestion, source acquisition, indexing, streaming, and
agent orchestration remain in their existing packages.

## Tools and routing

- `list_project_documents` lists project PDFs with their document IDs, display
  titles, `source: "project"`, and exact stored filename as `reference`.
- `retrieve_project_context` finds evidence about a topic using semantic search.
  Results carry source/reference and a suggested line offset when known.
- `statement_search` finds named or numbered statements within a document, with
  an optional canonical line offset for expansion.
- `external_source_search` searches the enabled nLab, Stacks, and Wikipedia
  corpora; results and linked articles supply source/reference and positions.
- `arxiv_search` discovers papers using official bibliographic metadata.
- `read_source(source, reference, offset=1, limit=200)` reads a known resource or
  continues through it. These are its only model-visible arguments; runtime
  project and citation state remain hidden.

The reader accepts `project`, `arxiv`, `nlab`, `stacks`, or `wikipedia`. References
are actual project filenames, arXiv IDs, canonical nLab page names, Stacks article
keys/tags, or Wikipedia article titles. They are copied from stored identities,
not derived from display titles. Known exact names work without prior discovery.
Project filenames are exact, case-sensitive names unique within a project,
enforced by database membership constraints; admission conflicts return HTTP 409.
The same filename may exist in another project. No filename is opened as a path.

`reference` locates content for reading. `source_ref`, when supplied by existing
citation machinery, identifies evidence in an exact `[source:<source_ref>]`
marker. Reading does not add inline citation support to sources that lack it.

## Windows and current content

Offsets are one-based source lines. Limits request up to 200 lines by default,
with a maximum of 2,000, subject to backend character bounds. Successful model
results contain only `source`, `title`, unnumbered `text`, `next_offset`, and an
optional `source_ref`. Continue with the same source/reference and `next_offset`;
null means EOF. Explicit offsets support seeking in either direction.

Each call reads the current available representation. Project reads prefer OCR
Markdown and fall back to embedded PDF text. Later calls can see newly completed
OCR. arXiv base and versioned IDs resolve the current version through the existing
metadata cache policy; a supplied version suffix does not pin the read. Actual
versions and acquisition details stay in backend provenance. Updates can shift
continuation positions; an out-of-range offset returns corrective guidance to
choose a valid position or restart at 1.

A completed read keeps its text and provenance internally consistent. Text size
bounds use the renderer's consumed position for continuation. Oversized single
lines have an explicit omission marker; omitted text is never represented by a
full-line PDF citation target. Missing or unavailable content produces a
recoverable error rather than a successful EOF.

## Structure and contracts

`registration.py` builds tools and admits replayed inputs using the same closed,
runtime-free schemas. Its reader branches authorize every call before using the
existing project, external-corpus, or arXiv service. `runtime.py` admits project
and response-scoped citation context. `read_file.py` remains the internal PDF
text/geometry adapter; it no longer caches representations across reads.

`types.py` describes mutable boundary JSON; `assistant_payloads.py` admits it as
closed immutable values. Reader artifacts discriminate `kind: "project"` for
PDF ranges/geometry and `kind: "external"` for source-specific article evidence.
Streaming selects presentation from that kind. The retained tool discriminator
is `tool-read_source`; the current schema is replaced in place with no old-reader
adapters or protocol version increment.

The unified reader remains advertised when external sources are disabled so
project PDFs remain readable. Execution rechecks project membership and current
external-source settings. Invalid input and expected availability failures are
recoverable; internal programming errors propagate.
