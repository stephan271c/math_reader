# PDF Chat Tools

This package owns the model-visible tools used by the PDF chat agent. It turns
LangChain tool calls into project-scoped document operations and returns compact
model content alongside source artifacts that the chat UI can render as
citations and document highlights.

The package does not own agent orchestration, prompting, streaming transport,
document ingestion, semantic indexing, or statement indexing. Those concerns
live in the surrounding `agent`, `chat.streaming`, `rag`, `documents`, and
`statement_index` packages.

## Structure

- `registration.py` is the primary entry point. `build_pdf_chat_tools()` creates
  the canonical `list_project_documents`, `retrieve_project_context`,
  `statement_search`, and `read_file` LangChain tools. It also owns canonical
  validation of tool inputs replayed by the stream mapper.
- `runtime.py` admits LangChain runtime context and exposes the active project,
  database session factory, and tool-call ID as `PdfChatToolRuntime`.
- `document_target.py` validates retrieval scope and its optional document ID.
  `document_access.py` enforces project membership before a tool reads data for
  a concrete document ID.
- `project_documents.py`, `retrieval.py`, `statement_search.py`, and
  `read_file.py` implement the four tool operations against project, document,
  retrieval, and statement-index services.
- `artifacts.py` builds compact citation references and the richer source
  payloads used for viewer highlights. `types.py` defines the mutable JSON
  shapes at the LangChain/model boundary.

## How it works

1. `create_pdf_chat_agent()` calls `build_pdf_chat_tools()` and registers the
   resulting tools with the LangGraph agent.
2. A registered wrapper validates model arguments and converts runtime context
   to `PdfChatToolRuntime`; document-specific tools require explicit IDs.
3. The implementation authorizes each concrete document target against the
   active project, then
   delegates to repositories, retrieval, or statement-index services.
4. Retrieval, statement search, and file reads pair model-facing results with
   source artifacts. The streaming layer validates these outputs and emits
   citation/source data separately from prose tool output.

`retrieve_project_context` is the general evidence path. Retrieved statement
names can lead to `statement_search` for exact statement and proof content;
`read_file` provides bounded document-text windows when line-level context is
needed. It prefers OCR Markdown and transparently falls back to embedded PDF
text for the remainder of the assistant run. `list_project_documents` supplies
document IDs for explicit targeting.

## Usage

Production code should import `build_pdf_chat_tools` from
`app.chat.agent.tool.registration` and provide the session factory, settings,
and embedding runtime. The package root intentionally does not re-export the
builder. The `*_impl` functions are implementation seams used by registration
and focused tests, rather than additional model-visible tools.

The stream mapper also imports `canonicalize_pdf_chat_tool_input()` from
`registration.py` so stored or streamed calls are admitted through the same
runtime-free Pydantic schemas as live tool calls. Keep that schema map aligned
with the registered tool set.

## Key invariants

- All document-specific operations are bounded by `project_id`; an arbitrary
  document UUID is never sufficient authorization.
- Retrieval requires an explicit project/document scope. Statement search and
  file reads always require an explicit document ID from the context or list tool.
- Model-facing document-text line numbers and `read_file` offsets are one-indexed.
  Pagination advances by source line even when a long line is split for display,
  and both line-count and total-character limits bound each response.
- Model results stay compact. Viewer geometry, page indices, and snippets
  belong in artifacts, joined to model results by stable citation/source
  references. The streaming projection attaches the originating tool-call ID
  when it emits UI data chunks.
- Multi-document retrieval prefixes chunk references with a compact document
  alias; single-document retrieval keeps the chunk ID as the source reference.
- Statement search is document-local name lookup, not a semantic fallback for
  arbitrary prose queries. It returns up to five candidates with distinct
  source references when display names collide.
