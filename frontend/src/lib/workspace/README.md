# Workspace State and Data Contracts

This directory defines the shared data contracts behind the frontend workspace. It
owns query definitions for project-level data, persisted PDF workspace preferences,
and the snapshots used to associate a viewer state with a chat thread. UI rendering,
route transitions, PDF hydration, and chat lifecycle orchestration live in their
respective hooks and `sections/` modules.

## Structure

- `query-options.ts`: canonical TanStack Query options for projects, project
  documents, and paginated project threads. These options are shared by browser
  hooks, cache utilities, mutations, and server prefetching.
- `initial-data.ts`: resolves workspace search parameters and produces dehydrated
  query state for the app entry point. Its fixed inventory is projects, then the
  selected project's documents and first thread page only when `projectId`
  explicitly names a project returned by the first query.
- `project-document-cache.ts`: patches status/progress snapshots into the
  canonical project-document list without replacing unchanged objects.
- `state-store.ts`: the public Zustand store for the active project preference and
  per-project open documents, active document, page positions, and update time.
- `state-types.ts` and `state-transitions.ts`: persistence shapes plus pure
  normalization, migration, filtering, and update rules used by the store and PDF
  workspace code.
- `thread-state.ts`: converts live viewer state and backend thread workspace state
  into stable backend-document snapshots for chat creation and restoration.
- `visible-scope.ts`: identifies the currently visible workspace by project and
  optional thread so asynchronous work cannot be applied to a stale
  route.

## How it works

At page load, `initial-data.ts` uses the query options to seed React Query. Browser
hooks reuse the same query keys and functions, so hydrated and client-fetched data
share one cache. The server uses one 1.5-second total budget with retries disabled;
on a query failure, cancellation, or deadline it dehydrates only successful data
and the ordinary browser hooks remain the recovery path. One structured timing
event records only the total duration, budget, and fixed project/document/thread
outcomes—never IDs, payloads, errors, credentials, or transport URLs. When status
polling is requested, the component hook polls a
focused status endpoint every five seconds for documents still processing or
awaiting title/concept extraction, then patches processing state, metadata state,
and display titles into the document-list cache without dropping loaded pages.

For a project without a selected thread, PDF workspace hooks hydrate the viewer
from persisted Zustand state and write normalized viewer changes back to that
project. With a selected thread, the backend thread snapshot becomes the hydration
source instead. Before a chat run, the viewer is captured as a thread workspace
payload and tagged with its visible scope.

```text
route + server data -> hydration target -> PDF viewer
                                      -> project preference or thread snapshot
```

## Usage

Use `projectsQueryOptions`, `projectDocumentsQueryOptions`, and
`projectThreadsInfiniteQueryOptions` whenever code needs the corresponding query;
do not duplicate their keys or fetch behavior. The React hooks in
`hooks/use-server-state.ts` are the usual component-facing wrappers and own
document status polling plus cursor-based **Load more** state.

Use `useWorkspaceStateStore` for persisted project preferences. Consumers that
receive untrusted or stale document state should use the exported normalization and
filter helpers rather than manipulating the persisted shape directly.

Use `buildWorkspacePayload` to build shared PDF state for thread capture and
project persistence, `threadWorkspaceReadToProjectWorkspace` to adapt a backend thread snapshot
for viewer hydration, and `sameVisibleWorkspaceScope` before committing work that
crosses an asynchronous boundary.

## Key invariants

- Persisted IDs are trimmed and deduplicated; blank IDs are rejected or discarded.
- The active document must be open. Page entries are retained only for open
  documents and must be positive integers.
- Empty per-project workspaces are removed, and `updatedAt` changes only when
  normalized workspace content changes.
- Thread payloads contain backend project document IDs only. Local viewer IDs are
  resolved through the viewer identity adapter, and unresolved or non-project
  documents are omitted.
- Visible scope equality is exact across project ID and thread ID.
- Server prefetch always uses the configured internal transport, uses
  origin-independent logical query keys with `no-store`, and stays empty during
  mocked E2E runs. Navigation parameters cannot select a request origin.
- Initial prefetch is request-local and read-only: it has no retries, mutations,
  durable state, or post-deadline background query work. TanStack Query deadline
  cancellation reaches consumed fetch signals. The current App Router Server
  Component API does not expose the incoming HTTP request's abort signal; callers
  that do have a signal can pass it to the loader.
