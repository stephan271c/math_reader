# Frontend Test Fixtures

This directory provides the controlled browser environment used by the frontend
Playwright suites. It primarily replaces backend interactions with typed,
deterministic in-browser mocks and supplies probes for behavior that is
difficult to assert through the visible UI alone. Transport-specific scenarios
may use an owned, controlled local server.

The fixtures own test state, API interception, synthetic PDFs, and browser
contract enforcement. Product behavior belongs in `src/`; journey-specific
assertions and UI actions that are not broadly reusable belong in the calling
spec files or their adjacent test-support modules.

## Structure

- `test.ts`: the primary Playwright entry point. It re-exports `test`, `expect`,
  and common Playwright types while wrapping every page in the browser contract.
- `api-core.ts`, `api-routes.ts`, and `api-factories.ts`: shared API plumbing,
  generated-client-aligned route matching, deterministic domain objects, and
  small valid PDF payloads.
- `sidebar-workflow.ts` and `sidebar-workflow/`: the broad project, document,
  thread, chat, anchor, statement, and settings mock used by sidebar-oriented
  journeys. The top-level module composes the domain handlers and exposes the
  supported setup function and scenario constants.
- `workspace-persistence.ts` and `workspace-persistence/`: a stateful workspace
  scenario plus focused import surfaces for chat, persistence, PDF-workspace,
  and project/document helpers.
- Scenario fixtures such as `fullscreen-modal.ts` and
  `resumable-chat-lifecycle.ts`: purpose-built environments for behavior that
  needs different state or transport semantics. The resumable lifecycle fixture
  uses a controlled local HTTP server because stream detachment and resumption
  cannot be modeled faithfully by ordinary route fulfillment.
- Browser helpers such as `browser-support.ts`, `browser-contract.ts`, and
  `pdf-selection-interaction.ts`: storage setup, contract recording, clipboard
  and embedded-viewer probes, and coordinate-based PDF interaction.
- `document-annotations.ts`, `canonical-chat-history.ts`, and
  `project-document-navigation.ts`: reusable stateful annotation/history
  handlers and visible document/PDF-readiness navigation helpers.

## How it works

1. A spec imports `test` and `expect` from `./fixtures/test`, which installs
   console, page-error, and external-request checks for the page lifetime.
2. The spec installs a scenario mock, usually through a top-level `setup...Mocks`
   function. That function creates isolated state and registers ordered API
   handlers through `installMockApi` at the application's configured browser API
   origin.
3. The application runs normally against those intercepted routes. Handlers
   match the method and generated API path, mutate scenario state when needed,
   and return deterministic backend-shaped responses.
4. The spec asserts visible behavior and may inspect a narrowly scoped request
   log only when it proves ordering or a boundary that the page cannot expose.

## Usage

Browser specs should import Playwright runtime values from `./fixtures/test`,
not directly from `@playwright/test`; type-only imports are allowed when the
wrapper does not re-export a needed type. Install the smallest scenario fixture that
covers the journey before navigating to the application, then interact through
the UI. Prefer a scenario's top-level setup function and exported constants over
importing its internal handler modules.

Use `apiRoutes`, `buildApiPath`, and `matchApiRoute` when adding mock endpoints.
They are tied to the generated API client types, so fixture paths and path
parameters remain checked against the frontend's backend contract. A few unit
tests also import this route layer to verify production API call sites.

Use the focused `workspace-persistence/*` modules when a test needs only one
part of that scenario's public surface. They intentionally re-export the
implementation from `workspace-persistence.ts`; they do not define independent
fixture state.

## Key invariants

- Mock API handling is fail-closed: `OPTIONS` is handled centrally, the first
  matching handler owns a request, and any other `/api/v1` request is recorded
  as a browser contract violation and aborted.
- Unexpected console errors, page errors, and external network requests fail the
  test. Expected failures must be registered explicitly and must actually occur.
- Scenario data uses stable IDs and timestamps so URL state, persistence, and
  request-log assertions stay reproducible across browsers and retries.
- Product URLs never override the API origin. Transport-specific fixtures keep
  any controlled server address internal and intercept requests at the one
  configured browser origin.
- Each setup call creates fresh mutable scenario state. Do not share returned
  logs, probes, pages, or controlled servers between tests.
- Handler ordering is significant when routes overlap. Keep general transport
  behavior in `api-core.ts` and domain-specific mutations in scenario handlers.
- Synthetic PDFs are deliberately minimal but structurally valid. Add fixture
  complexity only when a browser behavior depends on that PDF feature.
- Document prose, publication metadata, and external page identities follow the
  shared [fixture provenance policy](../../../TEST_FIXTURES.md). Generate examples
  from the wrapping, rendering, or protocol property under test.
