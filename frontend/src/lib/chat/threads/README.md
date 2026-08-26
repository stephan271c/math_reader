# Chat Thread Cache Coordination

This directory owns the client-side cache contracts for project chat threads.
It translates backend thread summaries into paginated TanStack Query data,
provides the thread directory consumed by the chat runtime, and keeps related
thread, message, and document-anchor projections coherent after mutations.

Backend requests and query option construction live in `lib/api/chat` and
`lib/workspace/query-options`. Thread ownership, navigation, live chat state,
and UI presentation remain in `sections/chat`, `sections/navigation`, and
`sections/workspace`; this directory does not manage those lifecycles.

## Structure

- `pagination.ts`: Defines pagination profiles, page parameters, visible-page
  projection, deduplication, and reflow when a newest thread is prepended.
- `history-cache.ts`: Owns bounded canonical message pages. Older keyset pages
  prepend only within one revision; a newer revision replaces the cache with
  one newest page and clears its older continuation.
- `list-cache.ts`: Main thread-list interface. It adapts infinite-query pages to
  cursor-based runtime listing and finds, publishes, removes, or invalidates
  cached thread projections.
- `anchor-cache.ts`: Updates or invalidates document chat-anchor queries when
  an anchor changes or a thread disappears.
- `selection-highlight-cache.ts`: Cancels and invalidates the exact document/page
  ranges affected by a committed selection handoff, or the full thread scope
  when the affected range is unknown.
- `destructive-cache.ts`: Coordinates cache cleanup after confirmed thread or
  project deletion, including details, messages, lists, anchors, and cached
  document-derived data.

The colocated tests are the executable contract for overlapping pages, cursor
behavior, cache scoping, mutation races, and destructive cleanup.

## How it works

```text
backend thread summaries
  -> profile-aware infinite query pages
  -> visible, ID-deduplicated projection
  -> navigation history or runtime thread directory

successful mutation
  -> cancel/patch or remove scoped query projections
  -> invalidate the project thread prefix when canonical refresh is needed
```

Production profiles request one extra row beyond the visible count. That row
acts as a continuation sentinel, so adjacent pages intentionally overlap at
their boundary. Pagination helpers hide sentinels, deduplicate thread IDs, and
advance offsets by visible rows rather than raw response length.
This is project thread-directory pagination only. Canonical message history uses
revision-bound keyset cursors and the explicit **Load earlier messages** action.

`ProjectThreadDirectory` exposes those shared cached pages through the
cursor-shaped interface required by the remote chat runtime. It first consumes
all available pages, fetches at most one continuation for a cursor request, and
does not deliver the same canonical thread twice during one traversal.

## Usage

Import the focused module directly; there is no directory-level barrel.

- UI lists call `useProjectThreadsInfinite` with a profile, then rely on the
  rendering helpers in `pagination.ts` indirectly through that hook.
- The chat runtime creates a `ProjectThreadDirectory` with
  `projectThreadDirectoryForQuery` and passes its `list` result to the remote
  thread adapter.
- After create succeeds, use `publishProjectThread` when stale in-flight list
  reads must be fenced before publishing. Rename flows use
  `publishProjectThreadRename`; fork flows that already own sequencing can
  `upsertProjectThread` and invalidate the project thread scope.
- After confirmed deletion, use the destructive-cache entry points rather than
  independently clearing individual thread representations.
- Anchor-producing flows can use exact document scopes; use an `unknown` scope
  only when every cached document-anchor query must be invalidated.
- Selection-handoff flows should invalidate exact document/page ranges when
  known and use the `unknown` selection-highlight scope only when every cached
  range for the thread must be refreshed.

All cache access is mediated by `queryKeys` and a caller-provided `QueryClient`.
These helpers do not make mutation requests themselves.

## Key invariants

- Cache operations use one configured backend and are scoped by the relevant
  project, document, and canonical thread identities. The transport origin is
  deliberately absent from cache identity.
- Thread identities at this boundary are canonical IDs. List summaries may be
  used for navigation placeholders but never masquerade as full thread detail.
- Pagination profile keys are stable cache contracts. Any new profile that can
  receive optimistic publication must be registered with matching pagination
  semantics in `list-cache.ts`.
- Directory cursors belong to one `ProjectThreadDirectory` traversal. A cursor
  from an older generation or another instance is stale and is rejected.
- Removal preserves existing object identity when nothing matched and does not
  synthesize absent caches. This avoids unnecessary observer updates.
- Call destructive helpers only after backend success. They reconcile known
  client projections and do not replace server invalidation when a fresh
  canonical view is required.
