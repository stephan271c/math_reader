# PDF Chat Tools

Math Reader owns the descriptions and argument guidance for eight tools in
`../../tool_contract.py`. The final provider schemas are closed and pass through
external-source authorization before model binding. Disabled external sources
remove their corresponding searches; with all sources enabled the surface is:

| User need | First tool | Follow-up |
| --- | --- | --- |
| PDF question, topic, or where a concept appears | `search_project` | Use retrieved chunks; `read_file` only for more surrounding text |
| Named theorem, lemma, or corollary | `search_statements` | Read the returned path and `start_line` if needed |
| Known path and position | `read_file` | Pass its `next_line` as the next `start_line` |
| Explicit PDF page, chapter, section, or current position | `read_file` with `location` | Use the resolved source text and continuation |
| Document or artifact inventory | `ls` | Search or read a selected identity/path |
| Locally available external reference | `search_external_sources` | Read an article or linked article path |
| arXiv paper discovery | `search_arxiv` | Read its returned path using the current-version identity contract |
| Explicit request to save or revise an artifact | `write_file` / `edit_file` | Read or edit the saved `/notes/` path |

Normal answers stay in chat. Artifact creation and editing require an explicit
user request. A known path from context or search does not require a preliminary
inventory call. Semantic PDF retrieval, statement lookup, local external discovery,
and arXiv discovery have distinct corpora and result contracts.

## Virtual paths and writes

- `/documents/{document-id}.md`: read-only project PDF text. Document identities,
  titles, and paths also appear in system context.
- `/notes/{filename}.md`: user-facing, flat Markdown artifacts. `write_file` creates
  or replaces; `edit_file` changes exact text in the latest committed version.
  Their model schemas and execution admission reject paths outside this area.
- `/external/{source}/{URL-encoded-reference}.md`: enabled external source text.
  Discover articles with `search_external_sources` or `search_arxiv`, then read
  their returned paths. External paths cannot be listed; `ls` inventories only
  documents and notes. Reads need no invocation-scoped reference registry.

No path opens a host file. The composite backend's internal StateBackend retains
conversation history for compaction and checkpoints. Application compaction can
write that internal state; the model's write/edit tools accept notes only.

## Contiguous reading and PDF locations

`read_file(file_path, start_line=1, limit=100)` uses source line numbers starting
at 1, matching search results, reading-position context, and citation ranges. Source
reads cap output at 2,000 lines and the existing 50,000-character bound. Responses
include the resolved path, `start_line`, `end_line`, and `next_line`
above the source text, plus a continuation call when more lines remain. The text
window is returned without line-number gutters or additional line wrapping, so
Markdown and LaTeX formatting is preserved. Text and citation provenance come
from the same read. A `start_line` below 1 is rejected; nonpositive limits
return an uninspected empty window.

Use the optional typed `location` instead of inventing a source line:

- `{"kind": "page", "page": 40}` uses PDF page 40, resolved from the
  persisted page-to-Markdown alignment or embedded PDF page text.
- `{"kind": "chapter", "heading": "3"}` and
  `{"kind": "section", "heading": "3.2"}` resolve structural Markdown headings.
  Exact heading text is also accepted. Missing or ambiguous headings fail explicitly.
- `{"kind": "current"}` uses the trusted current PDF/reading position and may omit
  `file_path`. A conflicting path or missing current position fails explicitly.

`location` cannot be combined with a nondefault `start_line` and only addresses project
PDFs. Unavailable alignment/structure returns a corrective error rather than
reading an unrelated position. Ordinary continuation uses the returned path and
`next_line` as the next `start_line`, without a locator. Project reads prefer OCR Markdown and fall back to
embedded PDF text; source updates can shift positions. arXiv reads resolve the
latest available version even when a returned reference has a version suffix.

`source_ref` identifies evidence with its exact `[source:<source_ref>]` marker.
Provenance middleware attaches read artifacts without loading the source again.
Saved notes retain original evidence separately from generated prose.

## Implementation

`registration.py` builds the four searches. `../filesystem_tools.py` customizes
Deep Agents filesystem descriptions through its supported hook and replaces its
reader with the typed text-only application binding. The allowed filesystem tool
list also determines the executable graph tools. `../pdf_chat.py` compiles under
a Math Reader harness identity with the default subagent disabled.
`../filesystem_middleware.py` preserves native conversation-file eviction and
checkpoint updates while adapting its generated read hint to `start_line`.

`../project_files/backends.py` routes virtual paths, checks project/source access
on every operation, and resolves typed locations. `read_file.py` owns PDF text and
geometry. `types.py` describes tool payloads; `../../assistant_payloads.py` admits
closed immutable values. Persisted messages and frontend presentation share only
the current tool variants.

The Deep Agents backend protocol retains its native skipped-line `offset` and
`next_offset`. Only the filesystem adapters translate those values; application
source readers, search results, and model instructions use source line numbers.
