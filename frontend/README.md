# Math Reader UI

This web app is the frontend client for the FastAPI backend in this repository. It manages project/document scope and submits chat turns with an ordered `selections` collection for Math Reader.

Chat uses one session-level assistant-ui remote thread-list runtime. Each thread
owns an independent AI SDK `useChat` runtime and posts directly to the backend's
`/stream` endpoint through `AssistantChatTransport`. Framework primitives own
submit, edit, regenerate/retry, stop, copy, scrolling, and canonical thread
switching. After a stream settles, persisted messages are refetched and imported
with their backend IDs so navigation never depends on an optimistic transcript.

## Setup

Use Node.js 24 or newer.

```bash
cd frontend
```

Install dependencies:

```bash
pnpm install
```

Run the app:

```bash
pnpm dev
```

The app will be available at `http://localhost:3000` by default.

## Testing

Run the local quality gate:

```bash
pnpm test
pnpm lint
pnpm format:check
pnpm build
```

Run Node unit tests:

```bash
pnpm test:unit
```

`test:unit` is the serial bounded aggregate: it applies per-case and aggregate
timeouts, a Node heap limit, a cgroup memory limit when user systemd is
available, and zero swap. Every unit process installs a fail-closed `fetch`;
tests must use a scoped mock or `withExpectedFetch` from `src/test/fetch.ts`.
For one file use `pnpm test:unit:file:bounded -- <path>`. Human debugging can
opt out of resource bounds explicitly with `test:unit:raw` or
`test:unit:file:raw`; those commands still deny unmatched network requests.

The bounded runners accept `TEST_TIMEOUT_SECONDS`, `TEST_CASE_TIMEOUT_MS`,
`TEST_NODE_HEAP_MAX_MB`, `TEST_MEMORY_MAX`, and `TEST_MEMORY_SWAP_MAX`. Keep
swap at zero in automation so memory growth fails visibly.

Run Playwright browser tests against Chromium:

```bash
pnpm test:e2e
```

Playwright starts or reuses the Next.js dev server at `http://localhost:3000`, so the e2e command does not require a separate frontend server. If you need another origin, set `PLAYWRIGHT_BASE_URL` so Playwright uses that same value for the server readiness check and browser `baseURL`. The default `pnpm test` command runs unit tests followed by the Chromium browser suite for fast local feedback.

Run the full cross-browser Playwright suite:

```bash
pnpm test:e2e:all
```

Use the Playwright UI for headed debugging:

```bash
pnpm test:e2e:ui
```

## Formatting

`pnpm format:check` is part of the frontend quality gate. Use
`pnpm format` before committing source, test, and config changes. Generated
OpenAPI output and `pnpm-lock.yaml` are excluded through `.prettierignore`;
refresh generated API files with `pnpm api:generate` and let `pnpm` own lockfile
formatting instead of formatting those files by hand.

## Lint Baseline

`pnpm lint` must exit successfully. As of this cleanup, the remaining warnings
are deliberate residual React migration items rather than ignored noise:

- 7 `react-refresh/only-export-components` warnings in files that currently mix
  providers/components with exported constants or hooks.
- 11 `react-hooks/set-state-in-effect` warnings in state synchronization flows
  that need behavior-preserving React refactors.
- 3 `react-hooks/refs` warnings around existing render-prop/ref ownership
  patterns.

Treat new warning categories or count increases as regressions.

## Usage

The web app expects the FastAPI backend to be running separately from `backend/`. Configure `NEXT_PUBLIC_API_URL` if needed, or use the default of `http://localhost:8000`.

The **Settings → OCR service** panel is a projection of backend-owned state. It
shows the active boot provider separately from the saved provider. Saving
GLM-OCR or MinerU can set `restart required`, but neither the browser nor an API
request switches the running worker. Stop and restart the full application to
activate the change. MinerU must be installed independently; select `PATH`
discovery or enter its full POSIX executable path. The panel preserves that path
exactly; the backend invokes MinerU as a trusted synchronous host CLI and keeps
provider selection out of document and Celery task payloads.

Typical local workflow:

```bash
cd /path/to/math_reader
./scripts/dev.sh
```

This launcher supports Linux, macOS, and WSL2. Run it inside WSL2 on Windows;
native Windows and Cygwin are unsupported.

The shared launcher starts the frontend, API, and worker with one immutable OCR
boot preference. Do not start the API or worker directly without explicitly
providing the same serialized `MATH_READER_OCR_BOOT_PREFERENCE` value to both.
