# Frontend Hooks

This directory contains the shared client-side hooks that translate backend,
URL, and persisted browser state into interfaces used by the workspace. It is
the integration layer between low-level API/query modules in `src/lib` and the
feature providers and components under `src/sections`.

Feature-specific rendering, backend request implementations, query-key
definitions, and the workspace navigation policy belong outside this directory.
The hooks here compose those facilities and enforce the state-management rules
that multiple features need to share.

## Structure

- **Server state** (`use-server-state.ts`): TanStack Query hooks and reusable
  query options for projects, documents, threads, message history, chat anchors,
  and statement data. This is the primary read interface for backend-owned data.
- **Workspace identity and routing** (`use-workspace-route-state.ts`,
  `use-active-project.ts`): parses the workspace query string through `nuqs`,
  exposes scoped route updates, and resolves the active project from route,
  persisted, and fetched project state.
- **Project writes** (`use-project-actions.ts`, `use-project-mutations.ts`): a
  provider-backed facade for create, ensure, rename, and delete operations. The
  lower mutation layer owns request admission and cache updates; the action
  layer connects successful writes to workspace navigation, chat-reader
  teardown, and persisted workspace cleanup.
- **Small state adapters** (`use-extraction-settings.ts`, `use-latest-ref.ts`):
  expose a stable extraction-settings projection and give async callbacks access
  to the latest render value without changing callback identity.
- `project-mutation-contracts.ts` defines the mutation variable shapes and
  stable mutation keys used to observe pending work across hook consumers.
- Co-located tests exercise query authority, mutation concurrency, cache
  reconciliation, and navigation races. The project-actions harness is test
  infrastructure, not an application entry point.

## How it works

```text
URL parameters + persisted workspace state + backend queries
                         |
                         v
       route state -> active project -> workspace scope
                         |
                         v
              navigation, chat, and PDF features

UI project command -> ProjectActionsProvider -> project mutation
                    -> backend + QueryClient cache
                    -> captured navigation/cleanup completion
```

Route and query hooks provide state; they do not decide how the workspace is
presented. That coordination is performed by the workspace scope and navigation
providers. Conversely, project actions capture navigation intent before a
request starts so a late response cannot overwrite a newer user selection.

## Usage

Import hooks directly through the `@/hooks/...` alias. Server-state hooks and
`useProjectMutations` require the workspace TanStack `QueryClientProvider`.
`useWorkspaceRouteState` requires `WorkspaceRouteStateProvider`, while
`useProjectActions` requires `ProjectActionsProvider` inside the workspace scope,
navigation, and chat-runtime providers. `WorkspaceRuntime` establishes the
application provider order; feature components should normally consume the
facades rather than recreate it.

Use `useProjectActions` for user-facing project management. Use
`useProjectMutations` directly only when the caller deliberately supplies its
own navigation and cleanup completion hooks. Use the exported query-option and
cache helpers when imperative fetches or cache hydration must share exactly the
same keys and semantics as the declarative hooks.

## Key invariants

- Query identity includes only the relevant project, document, canonical
  thread, and pagination-profile identities. Browser and server transports use
  the same logical keys, so dehydrated data hydrates without encoding an API
  origin. Missing required identities disable a query instead of issuing a
  partial request.
- Chat-anchor overlay queries use one bounded active-page window. Each HTTP
  response contains at most 100 anchors, while the hook follows opaque cursors
  and exposes the complete local `ChatAnchorOverlayRead[]` collection.
- Cached thread-list data is only placeholder detail. A selected thread becomes
  authoritative after a non-placeholder fetch completes after mount.
- Canonical message history is revision-monotonic: an older backend response
  must not replace a newer cached revision or satisfy a newer required revision.
- Equivalent in-flight creates, ensures, and deletes share one admitted request;
  renames are serialized per project. Pending flags are derived from shared
  mutation state for the application's configured backend.
- Project names are trimmed and empty names are rejected before a request.
  Successful writes reconcile the project list cache, while deletion also
  removes dependent thread state and local workspace state.
- Route presence and parsed route values are distinct: callers use the
  `has*Query` flags when an explicitly supplied empty/default value carries
  different meaning from an absent parameter.
