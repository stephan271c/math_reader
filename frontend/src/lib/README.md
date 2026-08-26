# Shared Frontend Library

This directory contains the frontend's reusable, framework-light contracts and
infrastructure. It sits between the application entry points, hooks, and feature
sections on one side and the backend, browser persistence, and PDF/chat domain
models on the other.

The library owns shared transport adapters, cache identities, domain
normalization, and small cross-feature utilities. React rendering, feature
orchestration, route transitions, and viewer/plugin lifecycles belong in
`components`, `hooks`, `providers`, and `sections` rather than here.

## Structure

- `api/`: the configured generated-client factory, shared error normalization,
  and handwritten adapters for operations with frontend-specific semantics.
- `api-client/`: generated OpenAPI schemas, endpoint functions, and fetch/SSE
  transport. It is a generated artifact beneath the handwritten API layer.
- `chat/`: shared thread, message, selection, citation, and cache contracts. Live
  assistant streaming and message rendering remain in `sections/chat`.
- `pdf/`: pure viewer-state, selection, highlight, identity, and positioning
  helpers used by the PDF and chat features.
- `workspace/`: TanStack Query definitions, persisted workspace state, initial
  server data, and thread/viewer snapshot conversions.
- `query-keys.ts`: canonical server-query and mutation identities shared by
  hooks, feature mutations, and cache helpers.
- `settings-store.ts`: the persisted Zustand store for agent and extraction
  model preferences.
- `document-status.ts`, `projects.ts`, and `frontend-logger.ts`: focused shared
  policies for document lifecycle display, active-project resolution, and
  sanitized API-error logging.
- `utils.ts`: the common Tailwind-aware class-name combiner used by UI code.

Each substantial child directory has its own README describing its supported
entry points and local invariants. There is no directory-level TypeScript barrel.

## How it works

```text
app / hooks / feature sections
       -> shared domain and cache contracts in lib
       -> handwritten API adapters or browser stores
       -> generated transport / backend or localStorage
```

Server reads generally begin with query definitions in `workspace/query-options`
or hooks in `hooks/use-server-state`, which use `query-keys.ts` and generated
operations through the configured client. The application has one configured
backend: `NEXT_PUBLIC_API_URL` is the build-time browser transport and
`MATH_READER_INTERNAL_API_URL` is the server-only runtime transport used for
SSR. Both transports address the same logical resources and therefore hydrate
the same cache entries. Semantic requests use handwritten API adapters.
Mutations explicitly update or invalidate their relevant caches. PDF, workspace,
and chat helpers exchange validated plain data so feature runtimes can
coordinate without duplicating identity and normalization rules.

## Usage

Import the narrow module that owns the contract, using `@/lib/<module>` paths.
Prefer `@/lib/api/*` over generated SDK operations when a handwritten adapter is
available, and use the canonical query option/key factories instead of creating
parallel cache identities. Consumers of chat, PDF, or workspace state should use
their provided constructors and transition helpers at subsystem boundaries.

Root-level modules are intentionally small shared policies rather than a general
dumping ground. Code used by one feature only should stay with that feature, and
React-specific composition should remain outside `lib`.

## Key invariants

- Backend cache identity is the actual resource identity within the one
  configured backend. Projects, documents, canonical threads, history pages,
  and pagination profiles remain distinct without embedding a public or
  internal transport origin in their TanStack Query keys.
- Canonical chat IDs, PDF document identities, and workspace snapshots must pass
  through their domain refinements before crossing subsystem boundaries.
- Generated files under `api-client` are regenerated from the backend OpenAPI
  schema; do not edit `*.gen.ts` by hand.
- Settings are browser-persisted and migrated by version. Model credentials are
  consumed only at request boundaries and must not be emitted to logs.
- `frontend-logger.ts` preserves structured API error context while redacting
  common credential forms; callers should pass unknown failures to `logApiError`
  rather than logging sensitive request objects directly.
- Document-status metadata is exhaustive over the generated backend status
  union. New backend statuses require an explicit frontend label, processing
  classification, and retry policy.
