# Frontend Source

This directory contains the application code for the Math Reader web client. It
turns a Next.js request and backend-owned workspace data into the project
navigation, multi-document PDF reader, and research chat interface.

The source tree is layered by responsibility: `app` owns framework entry
points, `views` assembles the page runtime, `sections` owns feature workflows,
and shared UI, state adapters, providers, and domain infrastructure sit below
those features. Build configuration, browser end-to-end tests, public assets,
and development scripts live at the `frontend/` root rather than here.

## Structure

- [`app/`](./app/README.md): Next.js App Router entry points, global styles,
  initial server prefetch, and the same-origin document PDF route.
- `views/WorkspacePage/`: the page-level composition boundary. It hydrates the
  shared query client and mounts the ordered workspace provider stack before
  rendering the reader workspace.
- [`sections/`](./sections/README.md): workspace-scale navigation, PDF viewer,
  chat, and layout features, including their feature-owned React contexts.
- `components/`: reusable, domain-agnostic visual primitives (shadcn/ui)
  used by feature sections.
- [`hooks/`](./hooks/README.md): shared React adapters for server state, route
  state, active-project resolution, and project mutations.
- [`providers/`](./providers/README.md): the application theme plus cross-feature
  query and pending-PDF-selection state. Workspace-scoped provider lifetimes are
  established by `WorkspacePage`; the theme is mounted by the root layout.
- [`lib/`](./lib/README.md): framework-light API, cache, persistence, chat, PDF,
  and workspace contracts, including the generated OpenAPI client.
- [`test/`](./test/README.md): shared unit-test setup, fail-closed fetch mocks,
  module stubs, and cross-feature fixtures. Feature tests otherwise stay beside
  their production modules.

Substantial children describe their own supported entry points and lifecycle
rules in local READMEs. The small `views` directory is documented here because
it exists only to assemble the single workspace page.

## How it works

```text
Next.js request + URL search parameters
  -> `app` prefetches and dehydrates eligible backend queries
  -> `views/WorkspacePage` hydrates the browser query client
  -> ordered workspace, navigation, chat, selection, action, and PDF providers
  -> `sections/workspace` renders navigation + PDF reader + chat
  -> hooks and lib adapters read or mutate backend/browser state
```

The route establishes initial data but does not own the interactive workspace.
After hydration, the client runtime derives the active API, project, thread,
and document scope and exposes semantic operations to the three feature panes.
Feature sections communicate through focused contexts and shared domain
contracts instead of importing one another's internal state.

## Usage

Next.js discovers `app/layout.tsx`, `app/page.tsx`, and files named `route.ts`.
The supported application-level React entry point is `WorkspacePage` from
`@/views/WorkspacePage`; it should be used instead of reconstructing its query
hydration or provider order. Within the runtime, import the narrow hook,
component, feature facade, or library module through the `@/*` alias rather
than introducing a source-wide barrel.

Use handwritten modules under `lib/api` for application-facing backend calls
when available. Files under `lib/api-client` are generated transport artifacts,
not a place for feature policy or manual edits.

## Key invariants

- Server and client ownership is explicit. Interactive providers and browser
  state remain behind client boundaries; request-time prefetch stays in `app`
  and framework-light loaders.
- Provider order is part of the application contract. Hooks should consume the
  runtime assembled by `WorkspacePage`, and scoped providers are recreated when
  the owning backend/project identity changes.
- Backend cache, workspace, selection, and viewer state must retain their API,
  project, thread, and document identities across asynchronous work; stale work
  must not publish into a newer scope.
- Shared layers stay domain-neutral or framework-light. Feature-specific UI and
  lifecycle coordination remain in their owning `sections` subtree.
- Unit tests run with network access denied by default. Tests must install
  scoped request expectations through the shared helpers in `test`.
