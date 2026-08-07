# Next.js Application Boundary

This directory is the frontend's Next.js App Router boundary. It turns an
incoming request into the hydrated Math Reader workspace, establishes
application-wide metadata, styles, and URL-query support, and exposes the small
same-origin PDF proxy route.

Workspace behavior does not belong here. Workspace-scoped provider composition
and feature UI live in `views` and `sections`; route-state hooks, query policy,
API wrappers, and generated clients live under `hooks` and `lib`. The global
theme provider is mounted here because it owns the document-wide color class.

## Structure

- `layout.tsx` is the root layout. It installs the Inter font, application
  metadata, global CSS, class-based light/dark theme provider, and the Next App
  Router adapter used by `nuqs`.
- `page.tsx` is the `/` entry point. It resolves request search parameters,
  prefetches eligible workspace queries on the server, and passes their
  dehydrated state to `views/WorkspacePage` behind a loading boundary.
- `globals.css` defines the Tailwind entry point, shared color tokens, and the
  few workspace-wide animation and layout utilities.
- `api/documents/[documentId]/pdf/route.ts` implements
  `GET /api/documents/:documentId/pdf`. It validates the document UUID and
  streams the corresponding backend PDF through the frontend origin. Its
  behavior is covered by the top-level `api/document-pdf-route.test.ts`; the
  intermediate route directories are only App Router path segments.

## How it works

```text
GET /?projectId=...&apiUrl=...
  -> root layout and nuqs adapter
  -> server-side workspace query prefetch
  -> TanStack Query dehydration
  -> WorkspacePage hydration and client provider stack
  -> navigation, PDF reader, and chat workspace
```

`page.tsx` is always rendered dynamically. The initial-data loader first
prefetches projects and, when `projectId` is present, normalizes it to the
requested project or the first available project, then prefetches that project's
documents and thread history. The hydrated page then
hands ownership to the client runtime assembled by `views/WorkspacePage`.

The PDF route is independent of page rendering. It builds the upstream path
with the generated API client, fetches from the configured backend without
caching, and streams successful bodies while preserving selected response
headers. Backend failures retain their status and text body; transport failures
become a `502` response.

## Usage

Next.js discovers `layout.tsx`, `page.tsx`, and `route.ts` by convention; feature
code should normally enter through `WorkspacePage` rather than importing files
from this directory. The HTTP surfaces owned here are `/` and the same-origin
PDF proxy route. The main PDF viewer currently uses the API wrapper in
`lib/api/backend` for backend PDF loading, so callers should not treat the proxy
implementation as a general API-client layer.

## Key invariants

- Initial workspace server requests use `no-store`. A caller-supplied `apiUrl`
  is eligible for server prefetch only when its origin is the configured default
  or is explicitly allowlisted by `INITIAL_WORKSPACE_API_URL_ALLOWLIST`.
- A URL without an explicit `projectId` is prefetched only with the projects
  list so browser-persisted project selection can win during hydration.
- `NEXT_PUBLIC_E2E=1` deliberately produces empty server hydration, allowing
  browser tests to install request mocks before any workspace data is fetched.
- The PDF proxy accepts UUID-shaped IDs only, never accepts an upstream URL from
  the request, disables caching, and does not buffer successful PDF bodies.
