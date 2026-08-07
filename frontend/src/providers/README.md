# Workspace Providers

This directory contains the small set of client-side providers whose state is
shared across major workspace features. It owns the workspace TanStack Query
client and the ordered pending-PDF-selection collection consumed by both the PDF
viewer and chat. It also owns the application-wide class-based theme boundary.

Feature-specific contexts stay with their owning subsystem under `src/sections`,
while backend calls, query definitions, document identity rules, and PDF
highlight construction live in `src/hooks` or `src/lib`. These providers expose
shared state and lifecycle operations; they do not render workspace UI or
coordinate viewer behavior themselves.

## Structure

- `query-client-provider.tsx` creates the workspace `QueryClient` and is the
  production entry point for hooks that use TanStack Query. It gives queries a
  one-minute stale window and retains one client across browser remounts.
- `selection.ts` defines `SelectionProvider`, `useSelection`, and the pending
  selection contracts. It admits raw viewer selections, binds them to backend
  document identities, tracks resolution state, and exposes focused removal and
  scope-cleanup operations.
- `theme-provider.tsx` wraps `next-themes` with the supported `light` and `dark`
  classes, a light default, no system-theme inference, and transition suppression
  while the theme changes.
- Co-located tests cover hydration behavior, pending-selection admission and
  ownership, and provider-boundary contracts.
- `pdf-viewer/` contains a focused transient-highlight contract test only. The
  production PDF viewer contexts, selection orchestration, and highlight
  lifecycle are implemented in `src/sections/pdf-viewer`; this nested test path
  is not a provider API.

There is no barrel export. Consumers import the concrete provider or hook they
need.

## How it works

```text
server-prefetched queries -> HydrationBoundary -> browser QueryClient
                                              -> workspace query hooks

PDF selection -> reserve ordered entry -> resolve or use raw fallback
              -> chat captures ready entries -> viewer facade removes entries
                                             and their owned highlights
```

`WorkspaceQueryClientProvider` creates a fresh client during server rendering
but reuses a module-level client in the browser. `WorkspacePage` mounts the
provider outside the hydration boundary so server-prefetched workspace data is
merged into the same client used by application hooks.

`SelectionProvider` stores each accepted selection immediately as `resolving`.
The PDF selection runtime resolves its text and geometry, then marks it `ready`;
the chat runtime will not submit while any entry is still resolving. Removal
returns captured entries where needed so the viewer layer can retire the
matching asynchronous work and transient highlight owner.

The root app layout mounts `ThemeProvider` outside the workspace runtime so
document-wide theme classes are available to both application and portal UI.

## Usage

`WorkspacePage` is the application composition point for
`WorkspaceQueryClientProvider`. Query consumers should use the shared query
hooks and options instead of creating another client or duplicating cache keys.

`WorkspaceSelectionScope` mounts `SelectionProvider` for the current API URL and
project, keyed by that pair so switching workspace scope starts with an empty
collection. PDF selection code uses `useSelection()` to reserve and resolve
entries; chat reads the same entries for message submission. User-facing entry
removal should go through the PDF viewer selection facade when highlight and
resolution cleanup must remain coupled.

Use the root `ThemeProvider` rather than mounting a second `next-themes`
provider inside a feature. Theme consumers can use the normal `next-themes`
hooks beneath the app layout.

## Key invariants

- `useSelection()` is valid only beneath `SelectionProvider`; its `scope`
  identifies the API/project owner of every entry in that provider instance.
- Pending entries preserve admission order. An issued entry ID is never reused
  during the provider lifetime, even after its entry is removed.
- Admission is atomic and capped at 32 entries and 50,000 Unicode code points
  per selection. An oversized resolved value keeps the admitted raw fallback
  instead of replacing it.
- Resolution updates must match the reserved entry's backend and viewer
  document identities. Document cleanup may match either identity alias through
  the shared PDF identity rules.
- Provider removal owns collection state only. Aborting resolution work and
  clearing transient annotations remain responsibilities of the PDF selection
  subsystem.
