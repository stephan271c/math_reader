# Frontend API Adapters

This directory is the frontend's handwritten boundary around the generated
OpenAPI client in `@/lib/api-client`. It exposes application-oriented operations
for projects, documents, persisted chat threads, and restart-scoped preferences while
normalizing request payloads, response shapes, and backend failures.

It does not own server-state caching, optimistic updates, UI notifications, or
chat streaming. Those concerns live in the hooks, workspace/chat cache helpers,
and chat runtime that call these adapters.

## Structure

- `client.ts`: creates an origin-isolated generated client, installs the shared
  error interceptor, and preserves abort/error semantics. Generated operations
  already use the data-only response style configured in `openapi-ts.config.ts`.
- `backend.ts`: semantic document operations for uploads/imports, extraction
  retries, and binary PDF reads. It also re-exports the generated resource types
  used throughout the frontend.
- `chat.ts`: persisted thread listing and lifecycle commands plus canonical
  message-history reads. It converts backend chat records into the frontend's
  branded thread IDs and `PdfChatMessage` representation.
- `ocr-settings.ts`: aliases for backend-owned OCR preferences and status plus
  the runtime equality helper used by settings state; the settings feature calls
  the generated operations directly.
- `vector-embedding-settings.ts`: aliases for the backend-owned embedding-device
  preference and active/configured restart status.
- `errors.ts`: the shared `ApiError` model and helpers for recognizing structured
  backend error codes and HTTP statuses while preserving aborts.
- Co-located tests verify payload serialization, route contracts, response
  normalization, and error behavior against controlled fetch fixtures.

## How it works

```text
hooks and feature runtimes
        -> focused adapter function in this directory
        -> generated OpenAPI SDK/client
        -> FastAPI backend
        -> normalized frontend type or ApiError
```

Transport-only operations call the generated SDK through `backendClient(apiUrl)`.
The document adapters translate UI extraction settings into the backend's
multipart or JSON schema. Chat reads enforce frontend runtime contracts,
including required workspace state and canonical-history revisions.

## Usage

Import from the focused module rather than from generated SDK files when a
handwritten adapter exists:

- Use generated SDK operations with `@/lib/api/client` for straightforward CRUD
  and `@/lib/api/backend` for semantic document commands and shared resource
  types.
- Use `@/lib/api/chat` for persisted thread directory, lifecycle, and history
  operations. The live assistant stream is managed by the chat runtime, not here.
- Use `@/lib/api/ocr-settings` for settings type aliases.
- Use `@/lib/api/vector-embedding-settings` for embedding-device setting types.
- Use `@/lib/api/errors` when callers need structured branching or logging.

TanStack Query integrations in `@/hooks/use-server-state` and
`@/lib/workspace/query-options` are the usual read entry points. Mutating
features call these functions and then explicitly update or invalidate their
own caches; the adapters themselves are cache-agnostic.

## Key invariants

- Every operation uses an isolated client for its `apiUrl`; the generated
  singleton is never mutated across concurrent origins.
- Pass `AbortSignal` through where an adapter accepts it. Aborts remain named
  `AbortError` values so query and runtime cancellation keep their semantics.
- Full chat-thread responses must contain `workspaceState`. Thread creation must
  also return a UUID for the requested project, and each persisted-history page
  must carry a non-negative `canonical_revision` field.
- Extraction overrides are trimmed and serialized independently; blank values
  are omitted, and optional chunk limits must be finite and positive.
- `@/lib/api-client` is generated from the backend schema. Change adapters here
  for frontend policy, but regenerate the client rather than editing generated
  transport or schema files by hand.
