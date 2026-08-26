# Next.js Application Boundary

This directory is the frontend's Next.js App Router boundary. It turns an
incoming request into the hydrated Math Reader workspace, establishes
application-wide metadata, styles, and URL-query support.

Workspace behavior does not belong here. Workspace-scoped provider composition
and feature UI live in `views` and `sections`; route-state hooks, query policy,
API wrappers, and generated clients live under `hooks` and `lib`. The global
theme provider is mounted here because it owns the document-wide color class.

## Structure

- `layout.tsx` is the root layout. It installs the Inter font, application
  metadata, global CSS, class-based light/dark theme provider, and the Next App
  Router adapter used by `nuqs`.
- `page.tsx` is the `/` entry point. It resolves request search parameters,
  prefetches workspace queries over the configured internal backend transport, and
  passes their dehydrated state to `views/WorkspacePage` behind a loading
  boundary. Dehydrated query keys describe backend resources without embedding
  either the public or internal API origin.
- `globals.css` defines the Tailwind entry point, shared color tokens, and the
  few workspace-wide animation and layout utilities.

## How it works

```text
GET /?projectId=...&threadId=...
  -> root layout and nuqs adapter
  -> server-side workspace query prefetch
  -> TanStack Query dehydration
  -> WorkspacePage hydration and client provider stack
  -> navigation, PDF reader, and chat workspace
```

`page.tsx` is always rendered dynamically. The initial-data loader first
prefetches projects and, only when `projectId` exactly identifies a returned
project, concurrently prefetches that project's documents and first thread page.
The request-local work has a 1.5-second total budget and no retries; failures and
timeouts dehydrate only completed queries so browser hooks can recover normally.
The hydrated page then
hands ownership to the client runtime assembled by `views/WorkspacePage`.

## Usage

Next.js discovers `layout.tsx` and `page.tsx` by convention; feature
code should normally enter through `WorkspacePage` rather than importing files
from this directory. The HTTP surface owned here is `/`. The PDF viewer uses the
generated FastAPI client through `lib/api/backend`, including its cancellation
signal, so FastAPI remains the sole PDF delivery owner.

## Key invariants

- Initial workspace server requests use `no-store` and always target the
  server-only `MATH_READER_INTERNAL_API_URL` transport. Search parameters never
  influence the request origin.
- TanStack Query keys omit transport origins, so the server's internal requests
  hydrate the same logical cache entries used by browser requests to
  `NEXT_PUBLIC_API_URL`.
- Legacy `apiUrl` search parameters are ignored and removed by canonical server
  navigation; they are never treated as backend configuration.
- A URL without an explicit `projectId` is prefetched only with the projects
  list so browser-persisted project selection can win during hydration. Blank or
  invalid explicit selections are also projects-only.
- Each load emits one payload-free structured timing event for the fixed query
  inventory. It never logs data, identifiers, errors, credentials, or transport
  URLs.
- `NEXT_PUBLIC_E2E=1` deliberately produces empty server hydration, allowing
  browser tests to install request mocks before any workspace data is fetched.
