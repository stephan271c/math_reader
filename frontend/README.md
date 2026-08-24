# Math Reader UI

This web app is the frontend client for the FastAPI backend in this repository. It manages project/document scope and submits chat turns with an ordered `selections` collection for Math Reader.

Chat uses one session-level assistant-ui remote thread-list runtime. Each thread
owns an independent AI SDK `useChat` runtime and posts directly to the backend's
`/api/v1/chat/threads/{thread_id}/stream` endpoint through
`AssistantChatTransport`. Framework primitives own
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
`TEST_NODE_HEAP_MAX_MB`, `TEST_MEMORY_MAX`, and `TEST_MEMORY_SWAP_MAX`. Unit-test
automation keeps swap at zero so memory growth fails visibly.

Automation also sets `TEST_REQUIRE_AGGREGATE_TIMEOUT=1`. GitHub-hosted jobs
declare `TEST_EXTERNAL_MEMORY_BOUND=github-hosted`; the runners verify GitHub's
default environment metadata and the VM's finite `MemTotal` before accepting
that VM allocation as the outer catastrophic-runaway boundary. This is not a
fixed per-lane memory limit. Local runs stay best effort and print which cgroup
or timeout bound is unavailable.

Run Playwright browser tests against Chromium:

```bash
pnpm test:e2e
```

`test:e2e` is the bounded aggregate. Use `test:e2e:raw`,
`test:e2e:all:raw`, or `test:e2e:ui:raw` only for explicit human debugging.

The main Playwright lane is a mocked-browser contract suite. It starts an
isolated Next.js dev server on `http://127.0.0.1:3100`, fails on
unexpected console/page errors, unmatched API routes, and external traffic, and
shuts down its owned server after the run. Set `PLAYWRIGHT_BASE_URL` to use a
different dedicated origin. Ambient server reuse is disabled; opt into it only
for local debugging with `PLAYWRIGHT_REUSE_SERVER=1` after starting the matching
`NEXT_PUBLIC_E2E=1` server yourself. The default `pnpm test` command runs the
TypeScript check, unit tests, and then the Chromium mocked-browser suite.

For focused agent or CI diagnostics, run one browser file at a time through the
bounded runner: `pnpm test:e2e:file:bounded -- tests/example.spec.ts`. It
enforces one worker, an aggregate timeout, and a Node heap cap. Environments
with a justified memory budget may opt into a cgroup memory/swap limit with
`TEST_MEMORY_MAX` and `TEST_MEMORY_SWAP_MAX` when user systemd is available.

CI uses four explicit bounded commands:

- `pnpm test:e2e:ci:bounded`: selected Chromium contracts, 480 seconds.
- `pnpm test:e2e:real-pdf:bounded`: focused real-viewer smoke, 240 seconds.
- `pnpm test:e2e:production:bounded`: production SSR plus real FastAPI/PostgreSQL
  upload and chat stream, 420 seconds, without `NEXT_PUBLIC_E2E`.
- `pnpm test:e2e:compat:bounded`: the tagged Firefox/WebKit compatibility
  subset, 480 seconds.

All use one worker and run serially within their lane. On GitHub-hosted runners,
the host allocation is the outer memory bound rather than a fixed browser-lane
budget. The runner prints the active timeout, worker, project, configuration,
and memory-bound mode before starting. Failed CI runs upload the corresponding
trace, screenshot, and HTML-report directories.

Run the full cross-browser Playwright suite:

```bash
pnpm test:e2e:all:raw
```

This is an unbounded, opt-in path for human debugging.

Use the Playwright UI for headed debugging:

```bash
pnpm test:e2e:ui:raw
```

This is also an unbounded, opt-in path for human debugging.

## Formatting

`pnpm format:check` is part of the frontend quality gate. Use
`pnpm format` before committing source, test, and config changes. Generated
OpenAPI output and `pnpm-lock.yaml` are excluded through `.prettierignore`;
refresh generated API files with `pnpm api:generate` and let `pnpm` own lockfile
formatting instead of formatting those files by hand.

## Lint Baseline

`pnpm lint` must exit successfully. Warnings are visible technical debt, not an
implicit allowlist; treat new warning categories or count increases as
regressions. Fix lint errors before treating the local quality gate as green.

## Usage

The web app expects the FastAPI backend to be running separately from `backend/`.
Configure `NEXT_PUBLIC_API_URL` if needed, or use the default of
`http://localhost:8000`. `NEXT_PUBLIC_ASSISTANT_ID` sets the initial assistant
route value and defaults to `pdf_chat`.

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

The **Settings → Vector embeddings** panel similarly stores CPU or GPU mode,
with GPU as the default. The saved mode takes effect on the next full restart;
GPU mode currently targets CUDA or ROCm and falls back to CPU when neither is
available.

The shared launcher starts the frontend, API, and worker with immutable OCR and
vector-embedding boot preferences. Do not start the API or worker directly
without explicitly providing the same serialized
`MATH_READER_OCR_BOOT_PREFERENCE` and
`MATH_READER_VECTOR_EMBEDDING_BOOT_PREFERENCE` values to both.
