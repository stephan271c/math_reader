# Frontend Browser Contract Tests

This directory contains the Playwright suite for cross-component frontend
behavior. The tests run the real Next.js application in a browser, drive it
through user-visible workflows, and primarily replace backend services with
deterministic in-browser mocks. Resumable-stream tests use a controlled local
HTTP server where route fulfillment cannot model transport detachment.

The suite owns browser-level contracts across navigation, chat, workspace, and
PDF interactions. Component and domain-level unit tests normally stay beside
production code under `src/`. The focused production configuration also owns a
small real-backend lane so browser mocks and generated contracts cannot drift
independently.

## Structure

- `sidebar-*.spec.ts` and `chat-draft-navigation.spec.ts`: project, document,
  thread, chat-action, markdown, citation, and draft-navigation journeys rooted
  in the navigation and chat surfaces.
- `workspace-*.spec.ts` and `multi-document-selection-context.spec.ts`:
  workspace restoration, project/document transitions, PDF state, chat
  admission, and selection-context behavior across subsystem boundaries.
- `resumable-chat-lifecycle.spec.ts`: refresh, navigation, stop, deletion, and
  concurrent-thread contracts for resumable streaming.
- `pdf-link-navigation.spec.ts`, `transient-highlight-lifecycle.spec.ts`, and
  `transient-highlight-pointer.spec.ts`: focused interactions that depend on
  the real embedded PDF viewer, document geometry, selection, and pointer
  behavior.
- `pdf-dark-mode.spec.ts`, `pdf-annotation-persistence.spec.ts`,
  `toast-theme.spec.ts`, and
  `project-document-card-interaction.spec.ts`: theme propagation and focused
  viewer/card interaction contracts.
- `workspace-layout.spec.ts` and `fullscreen-modal-portals.spec.ts`: layout,
  resizing, collapse, fullscreen, and portal-placement contracts.
- `browser-contract.spec.ts`: self-tests for the fail-closed network and browser
  error guard used by every other spec.
- `production-full-stack.spec.ts`: production Next.js SSR hydration and one
  project → PDF upload → real FastAPI chat-stream workflow.
- `workspace-workflows-test-support.ts`: UI helpers shared by the closely
  related workspace specs; broader environment setup belongs in `fixtures/`.
- `fixtures/`: typed mock APIs, scenario state, synthetic PDFs, browser probes,
  and the wrapped Playwright entry point. See `fixtures/README.md` for its
  supported surfaces and internal boundaries.

## How it works

1. `playwright.config.ts` starts the mocked suite with `NEXT_PUBLIC_E2E=1`.
   `playwright.production.config.ts` builds and starts production Next.js plus a
   disposable real FastAPI/PostgreSQL server without that shortcut.
2. A spec imports `test` and `expect` from `./fixtures/test`, then installs the
   smallest scenario fixture needed before navigating. Mocked browser requests
   use the application's single configured public API origin; scenarios do not
   select a backend through workspace URLs.
3. Playwright drives the real UI while fixture handlers return backend-shaped
   data, mutate isolated scenario state, and record relevant requests.
4. Assertions cover visible behavior and, where the UI cannot expose a contract
   directly, a narrow request log or browser probe.
5. Teardown fails the test if it observed an unexpected API route, external
   request, console error, page error, or an expected failure that never
   occurred.

## Usage

Add browser journeys as top-level `*.spec.ts` files and import Playwright
runtime values from `./fixtures/test`, not directly from `@playwright/test`.
Type-only imports may come from Playwright when the wrapper does not re-export
the required type. Reuse a
fixture's top-level setup function and stable scenario constants when possible;
keep one-off UI actions and assertions in the calling spec or an adjacent
test-support module.

Run the bounded Chromium suite from `frontend/` with `pnpm test:e2e`. During
focused development, run one file with:

```bash
pnpm test:e2e:file:bounded -- tests/<name>.spec.ts
```

The CI Chromium gate is `pnpm test:e2e:ci:bounded` (480 seconds, one worker).
It covers the fail-closed browser contract, workspace replacement fencing, and
resumable chat. CI then runs `pnpm test:e2e:real-pdf:bounded` with a 240-second
aggregate timeout for the focused real-viewer cases. The GitHub-hosted VM
allocation is the outer catastrophic-runaway boundary, not a fixed per-lane
memory budget. Failure-only screenshots, traces, and HTML reports are written
under lane-specific `test-results-*` and `playwright-report-*` directories.

Run the production lane separately with:

```bash
pnpm test:e2e:production:bounded
```

It uses one Chromium worker and a 420-second aggregate timeout including the
production build and both servers. It deliberately omits `NEXT_PUBLIC_E2E`.

Tests tagged `@compat` form the enforced Firefox/WebKit subset: native
disclosure keyboard activation, fullscreen portal placement, PDF pointer/text
selection, and PDF theme propagation. Run both engines serially with:

```bash
pnpm test:e2e:compat:bounded
```

The compatibility lane uses one worker and a 480-second aggregate timeout. The
unfiltered cross-browser command remains an optional human investigation path.

## Key invariants

- Install route handlers and browser initialization before `page.goto`; the
  harness deliberately aborts unmatched backend and external requests.
- Keep workspace URLs limited to resource selection. The compatibility contract
  verifies that legacy `apiUrl` parameters are removed without contacting the
  supplied origin.
- Interact through the rendered UI for behavior under test. Use fixture logs or
  probes only for boundaries that cannot be observed reliably from the page.
- Each scenario setup returns fresh mutable state. Do not share pages, request
  logs, probes, or controlled servers between tests; specs may run in parallel
  outside the bounded single-worker lane.
- Stable fixture IDs, timestamps, and valid synthetic PDFs are part of the test
  contract; avoid incidental randomness that makes URL, persistence, or viewer
  assertions nondeterministic.
- Do not repeat `unhandledRequests` assertions in journeys. The wrapped fixture
  and `browser-contract.spec.ts` centrally prove the fail-closed behavior.
- Expected browser failures must be registered explicitly and consumed exactly;
  they are not a general way to suppress console or network violations.
