# Chat Domain Contracts

This directory defines the frontend's shared chat-domain boundary. It gives the
API layer, PDF selection pipeline, chat runtime, navigation, and message UI one
set of types and normalization rules for threads, messages, citations, model
settings, and selected PDF context.

Runtime ownership, streaming orchestration, and rendering live under
`sections/chat`. HTTP commands and generated transport schemas live under
`lib/api` and `lib/api-client`; this directory adapts those schemas but does not
send requests or own UI state.

## Structure

- `types.ts`: The central AI SDK message contract, including typed metadata,
  data parts, tool inputs and outputs, citation payloads, and canonicalized
  thread models.
- `scope.ts`: Model-setting types plus the lifecycle for local PDF selections:
  validation, document identity, display helpers, URL document scopes, and
  conversion to backend `ActiveSelectionRequest` values.
- `metadata.ts`: Projects persisted public assistant UI parts into supported
  `PdfChatMessage` parts and citation/highlight types.
- `canonical-thread-id.ts`: Refines settled backend thread IDs into the branded
  identity used by runtimes, caches, routes, and query keys.
- `threads/`: Coordinates paginated thread-list, message, anchor,
  selection-highlight, and destructive-mutation caches. See
  `threads/README.md` for its entry points and pagination rules.
- `config.ts` and `command-errors.ts`: Small shared boundaries for environment
  defaults and destructive-command error normalization.

The colocated runtime and type-contract tests cover selection admission,
persisted metadata, canonical IDs, request discrimination, and compatibility
between the backend SSE fixtures and the pinned AI SDK parser.

## How it works

```text
PDF viewer selection
  -> validated PendingSelection with viewer/backend identity
  -> backend identity resolution
  -> ActiveSelectionRequest attached to a submitted chat turn

backend thread/message response or SSE stream
  -> canonical thread ID and persisted metadata projection
  -> typed PdfChatMessage parts
  -> runtime, citation projection, and message renderers
```

`lib/api/chat.ts` is the main persisted-history adapter: it applies the
canonical ID refinement and metadata helpers while normalizing generated API
responses. `sections/chat/runtime` consumes the resulting domain types and uses
`backendSelectionsForChat` at the final submission boundary.

## Usage

Import the focused module directly; there is no directory-level barrel.

- Use `types.ts` for message, tool, citation, and normalized thread contracts.
- Construct local selection context through `createPendingSelection`, update its
  identity through `reidentifyPendingSelection`, and convert it only at the API
  submission boundary.
- Refine IDs received from a trusted backend boundary with
  `canonicalThreadId`; functions requiring `CanonicalThreadId` must not receive
  assistant-ui draft IDs.
- Use `metadata.ts` when restoring generated assistant-history `parts`. UI
  components should consume the projected message parts rather than reinterpret
  generated transport shapes independently.

## Key invariants

- A `CanonicalThreadId` is non-blank and cannot use the `__LOCALID_` prefix.
  Draft-to-canonical ownership transitions remain a runtime responsibility.
- A `PendingSelection` is branded, re-owned by its factory, has non-empty text,
  and contains at least one positive-area rectangle on a non-negative,
  zero-indexed page.
- Pending selections carry an explicit viewer or backend identity and never an
  ambiguous `document_id`. Every selection must have a backend identity before
  it is serialized for chat submission.
- Displayed page labels convert zero-indexed selection pages to one-indexed
  user-facing numbers; duplicate document IDs are removed when URL scope is
  serialized.
- Persisted human selections are read only from human messages. Persisted UI
  parts are accepted only in the supported completed/tool states, so an unknown
  generated contract variant fails visibly instead of being silently rendered.
- The tool union contains `ls`, `read_file`, `write_file`, `edit_file`,
  `search_project`, `search_statements`, `search_external_sources`, and
  `search_arxiv`. Semantic PDF questions use `search_project`; `read_file`
  reads contiguous context at a known path and location, and `ls` supplies an
  inventory when needed. Artifact writes and edits require an explicit user
  request; ordinary answers remain in chat.
- Project, arXiv, and corpus reads share the `tool-read_file` variant.
  Source positions use one-based `start_line` values; a returned `next_line`
  can be passed unchanged as the next read's `start_line`. Display results keep
  the requested line as `requested_start_line` and the actual inclusive range
  as `start_line` through `end_line`.
  Project geometry and external evidence keep their distinct result data parts,
  including the citation identity and actual text retained from each read.
- `data-saved-artifact-result` retains the committed artifact's project, stable
  identity, display name, and update timestamp. Stream and restored-history
  receipts refresh the owning project's artifact list and current detail cache.
- Highlight bounding boxes are refined when backend metadata becomes frontend
  citation data; PDF rendering and geometry behavior remain in `lib/pdf` and
  `sections/chat/citations`.
