# PDF Domain Utilities

This directory contains the framework-independent data contracts and geometry
helpers shared by the PDF viewer, chat citations, and selection context. It
translates viewer and backend payloads into validated application shapes, but
does not own React state, EmbedPDF plugin integration, network requests,
annotation lifecycles, or workspace persistence. Those responsibilities live
primarily in `sections/pdf-viewer`, `providers`, and `lib/workspace`.

## Structure

- `viewer-state.ts`: canonical readonly model for open viewer sessions, active
  document state, and translation between temporary viewer IDs and persistent
  backend document IDs.
- `selection.ts` and `selection-document-identity.ts`: convert EmbedPDF
  selections into chat selection contracts, enrich resolved selections, and
  compare selections across viewer and backend identities.
- `highlights.ts`: validate backend/tool highlight regions, choose preferred
  geometry, derive viewer rectangles, and calculate scroll targets.
- `add-to-context-positioning.ts` and `chat-anchor-positioning.ts`: pure layout
  calculations for selection actions and saved-chat anchor controls.
- Co-located tests define the validation, identity, immutability, and geometry
  edge cases expected by downstream runtimes.

## How it works

The main flows are:

1. EmbedPDF selection events are converted to a `PendingSelection` with
   page-space rectangles and viewer identity.
2. The selection runtime resolves the temporary viewer ID to a backend
   document, calls the backend, and merges resolved text and geometry through
   the helpers here.
3. Highlight helpers turn those regions, citation payloads, or tool results into
   drawable page-space rectangles and a scroll target. Viewer runtimes own the
   actual annotations and scrolling.
4. Overlay helpers project page-space rectangles through geometry callbacks
   supplied by the viewer, then clamp or hide controls according to the visible
   viewport.

Separately, `viewer-state.ts` supplies immutable state transitions and identity
selectors to the adapter runtime, navigation, workspace synchronization, and
selection cleanup.

## Usage

Import the focused module directly through `@/lib/pdf/<module>`; there is no
barrel entry point. Consumers provide runtime-specific capabilities—such as
page-to-content coordinate projection or the local-upload-to-backend ID
lookup—and receive plain objects without React or plugin dependencies.

Use `viewer-state.ts` constructors and transition functions when creating or
changing viewer session snapshots. Use `selection.ts` only at selection payload
boundaries, and normalize untrusted tool or backend highlight payloads before
passing them to annotation code. Overlay components should recompute positioning
helpers whenever scroll, zoom, or layout geometry changes.

## Key invariants

- Page indices are zero-based; rectangles use `[x0, y0, x1, y1]` page
  coordinates and must contain finite values with positive width and height.
- A project session's viewer ID is its backend document ID. A local upload keeps
  a separate viewer ID and becomes persistable only when an external lookup
  associates it with a backend document.
- Viewer snapshots are treated as readonly values. State helpers return new
  arrays, maps, and records rather than mutating published state.
- Pending selections retain their viewer identity even after acquiring backend
  identity, so document matching works before and after upload resolution.
- Invalid selection geometry rejects the entire raw selection; invalid
  highlight/tool regions are filtered out. Line regions take precedence over
  fallback PDF regions when drawable geometry exists.
- Positioning helpers do not read the DOM. Callers own coordinate projection,
  viewport observation, rendering, and interaction behavior.
