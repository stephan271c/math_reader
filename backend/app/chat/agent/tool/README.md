# PDF Chat Tools

This package owns semantic retrieval and external discovery, and the source
readers reused by `../project_files/`. Tools return model content and separate
source artifacts for citations, PDF navigation, and external article cards.

## Tools and routing

Deep Agents supplies the standard `ls`, `read_file`, `write_file`, `edit_file`,
and literal `grep` tools. Their signatures remain unchanged. Project identity
comes from trusted runtime context on each operation, including child agents.

- `/documents/{document-id}.md` exposes each project PDF as read-only text.
  `ls('/documents/')` pages through all project document identities. Titles and
  file paths are also supplied in the application-owned document context.
- `/notes/{filename}.md` exposes flat writable project artifacts. `write_file`
  creates or replaces a note, and `edit_file` replaces exact text in the latest
  committed version. These writes commit independently of chat completion.
- `/external/{source}/{URL-encoded-reference}.md` reads enabled external articles.
  `ls` shows sources discovered or read during this invocation. External `grep`
  searches the full current locally stored Markdown for known nLab, Stacks, and
  Wikipedia articles, even before a first read. It never enumerates unknown
  corpus entries or fetches remote text. arXiv search covers only up to eight
  retained read windows per article; no local-source snippets are retained.
  Missing local text, unread arXiv articles, and partial arXiv windows produce
  explicit incomplete-coverage tool errors, retaining useful partial matches.
  This qualification also applies to directory and cross-collection searches.
- Other paths use the framework's state backend for working material and
  offloaded tool results. They do not create project artifacts.

`delete`, `execute`, and `glob` are not model-facing tools. Project and external
collections reject writes; the artifact service enforces flat Markdown names.
No virtual path opens a host filesystem file.

`search_project` retains semantic retrieval across a project or explicit document.
`search_statements` finds named statements within an explicit document.
`search_external_sources` discovers enabled nLab, Stacks, and Wikipedia articles;
`search_arxiv` discovers papers from official bibliographic metadata. Discovery
results and linked articles carry usable `file_path` values and zero-based
suggested offsets. Source-native `source` and `reference` identities are retained
for provenance. Exact known paths work without mandatory discovery or prior reads.

## Windows and current content

`read_file(file_path, offset=0, limit=100)` follows the framework's defaults.
The backend caps source windows at 2,000 lines and the existing 50,000-character
bound. It translates zero-based tool offsets into the internal one-based source
readers, then translates continuation offsets back. The framework numbers source
lines and supplies continuation guidance. Negative offsets start at the beginning;
nonpositive limits return an uninspected empty window.

Project reads prefer current OCR Markdown and fall back to embedded PDF text.
arXiv references resolve the current version through the existing service policy;
a version suffix does not pin the read. Updates can shift continuation positions.
Text and provenance come from the same read. Oversized lines retain the existing
omission marker and never acquire an unsupported full-line PDF citation target.
`grep` reports one-based source line numbers for navigation; it creates no read
receipt or citation evidence. Use `read_file` at the matching line to cite it.
Complete local searches with no matches return the ordinary no-match result.

`source_ref` identifies evidence in an exact `[source:<source_ref>]` marker.
Filesystem provenance middleware attaches the original read artifact and citation
metadata without loading the source again. Saved notes carry original evidence
separately from generated prose, so note text never becomes PDF evidence.

## Structure and compatibility

`registration.py` builds only the four search tools. `runtime.py` admits project
and response-scoped citation context. `read_file.py` implements the internal
PDF text/geometry reader. `../project_files/source_reader.py` reuses the enabled
external-corpus and arXiv services. All reads recheck project membership or source
settings at execution time.
`../project_files/composite.py` narrowly adapts asynchronous grep aggregation:
Deep Agents 0.7 otherwise drops earlier collection matches and leaves paths
unprefixed when a routed backend returns an error with partial matches. The
adapter preserves native routing, caps, tool signatures, and result formatting.
Project collections and the application agent use asynchronous operations only;
the application exposes `astream`/`ainvoke`, with no synchronous filesystem path.

`types.py` describes tool payloads; `assistant_payloads.py` admits closed immutable
values. Source artifacts discriminate project PDF ranges from external evidence.
The former `read_source` and `list_project_documents` tools remain decodable in
historical messages but are no longer registered with the model.
