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
NEXT_PUBLIC_API_URL=http://localhost:8000 \
MATH_READER_INTERNAL_API_URL=http://localhost:8000 pnpm build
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

### User-invoked live-model diagnostic scenarios

The live-model lane is deliberately excluded from `pnpm test`, every ordinary
Playwright aggregate, CI, and scheduled automation. An ordinary request to
"run the tests" does not authorize it. Run it only after a user specifically
requests live-model or provider testing:

```bash
cd frontend
MATH_READER_RUN_LIVE_MODEL_E2E=1 pnpm test:e2e:live-models:bounded
```

This command may incur provider cost. It starts the normal development stack,
runs four sequential Chromium scenarios for Z.ai `glm-5.3` and the
exact OpenRouter free route
`nvidia/nemotron-3-ultra-550b-a55b:free`, then stops every process it started.
Each model receives the Cech-cohomology nLab/Stacks prompt and the
Attention-Is-All-You-Need arXiv prompt once. A whole scenario is never retried,
but the application's normal provider retries and agent tool recovery remain
enabled.

The web processes use dedicated ports (frontend `3102`, API `8102`), but
PostgreSQL, Redis, provider configuration, and synchronized search data are the
same as `scripts/dev.sh`. Stop the development stack first: the runner refuses
an already-running repository Compose stack or occupied live-test ports.
This lane is not a disposable database or a concurrently isolated environment.

Each scenario reports `clean` when the required path succeeds without an
intermediate failure, `recovered` when a provider/tool attempt fails or is
corrected before the durable answer succeeds, and `failed` when the required
path and final answer do not complete within the bound. These are diagnostic
outcomes, not a deterministic quality gate. Sanitized evidence retains every
ordered model/tool attempt and its IDs so a recovered result does not hide an
interoperability problem.

Before the first model request, preflight requires Docker, `curl`, `pnpm`,
`timeout`, `uv`, usable PostgreSQL and Redis services, and enabled server-side
provider connections for both exact routes. Configure credentials through the
existing encrypted provider settings UI/API; never place keys in this command
or repository files. The `nlab` and `stacks` sources must be enabled, fully
synchronized with the current index format, and searchable. The `arxiv` source
must be enabled and its normal search/read boundary must have network access.
The lane creates uniquely named projects and threads but does not change the
saved `agent_chat` model selection.

The launcher journals each exact project name before creation and deletes those
projects through the normal API before stopping the stack, on success or failure.
Project deletion settles active chats and removes their history and unshared
document records. Reports remain available after cleanup. Existing projects
from older runs are not automatically selected by name prefix.

If cleanup fails, the command fails and prints a retained
`.runtime/live-model-e2e.*/projects.txt` manifest. A hard interruption can also
leave a manifest there. After starting `scripts/dev.sh`, retry cleanup without
making any provider calls (replace the manifest path with the printed path):

```bash
cd backend
source .venv/bin/activate
uv run python -m tests.e2e.live_model_cleanup \
  --manifest ../.runtime/live-model-e2e.EXAMPLE/projects.txt \
  --api-origin http://127.0.0.1:8000
```

Successful cleanup empties the manifest; failed entries remain for retry.
A fully isolated live lane would need its own database, Redis, file storage,
and application configuration, plus provisioned provider routes and search
corpora. Dedicated HTTP ports alone do not provide that isolation.

Failures retain a trace, screenshot, scenario metadata, classification, and
server-side evidence under `test-results-live-models/`, an HTML report under
`playwright-report-live-models/`, and redacted copies of server logs under the
failure results directory. Provider credentials and authorization values are
not included in browser state or artifacts.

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
`NEXT_PUBLIC_API_URL` is the browser-visible API origin embedded in the client
bundle. Production builds require an absolute HTTP(S) URL and reject invalid
values; the host-native development default is `http://localhost:8000`.
Next.js server components and route handlers use the server-only runtime variable
`MATH_READER_INTERNAL_API_URL` for transport. Production requires an absolute
HTTP(S) URL reachable from the frontend server, while host-native development
defaults it to the public origin. Production Compose sets it to
`http://backend:8000`; browser code must not consume the internal variable.
`NEXT_PUBLIC_ASSISTANT_ID` sets the initial assistant route value and defaults to
`pdf_chat`.

The **Settings → OCR service** panel is a projection of backend-owned state. It
shows the active boot provider separately from the saved provider. Saving
GLM-OCR or MinerU can set `restart required`, but neither the browser nor an API
request switches the running worker. Stop and restart the full application to
activate the change. MinerU must be installed independently; select `PATH`
discovery or enter an absolute POSIX path to a MinerU project, virtual
environment, or exact executable. The panel preserves that configured path
exactly. On the execution host, Math Reader resolves only `.venv/bin/mineru`,
`venv/bin/mineru`, and `bin/mineru` beneath a directory, in that order, then
invokes the resolved executable as a trusted synchronous host CLI. It does not
activate the external environment or search recursively. Provider selection
remains out of document and Celery task payloads.

Typical local workflow:

```bash
cd /path/to/math_reader
./scripts/dev.sh
```

This launcher supports Linux, macOS, and WSL2. Run it inside WSL2 on Windows;
native Windows and Cygwin are unsupported.

When the dedicated corpus worker becomes ready, it queues one immediate
background due-source check. New or due corpora can begin synchronizing without
blocking backend or frontend readiness. Completed snapshots persist, and a
continuously running worker performs no recurring refresh; sources that become
due later wait until the next worker start.

Each launch prints and creates one log directory under
`.runtime/logs/<run_id>/`. Launcher, backend, frontend, Celery, and
external-source worker output remains visible in the terminal and is also
retained in separate component files. Local retention keeps at most ten launch
directories for seven days. Each component file is capped at 2 MiB with two
rotated backup segments, so one active process cannot grow a file without
bound.

These operational files are not product data, but they can still contain
exception messages, filesystem paths, identifiers, and details from the local
user environment. Review and redact them before uploading, exporting, or
sharing them. The launcher does not capture prompts, documents, or provider
payloads intentionally, and local logs must not be used to add such output.

The **Settings → Vector embeddings** panel similarly stores CPU or GPU mode,
with GPU as the default. The saved mode takes effect on the next full restart;
GPU mode currently targets CUDA or ROCm and falls back to CPU when neither is
available.

The shared launcher starts the frontend, API, and worker with immutable OCR and
vector-embedding boot preferences. Do not start the API or worker directly
without explicitly providing the same serialized
`MATH_READER_OCR_BOOT_PREFERENCE` and
`MATH_READER_VECTOR_EMBEDDING_BOOT_PREFERENCE` values to both.
