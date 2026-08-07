# Frontend Test Support

This directory provides shared infrastructure for frontend tests that run under
Node's built-in test runner. It makes browser-dependent component tests
deterministic, denies accidental network access, and supplies a small set of
cross-feature fixtures and module stubs.

Feature-specific harnesses and assertions stay next to the code they exercise.
Playwright fixtures and mocked browser API routes live under `frontend/tests`;
this directory is not the home of the end-to-end suite.

## Structure

- `fetch-guard.ts` installs the process-wide, fail-closed `fetch` used by the
  unit-test commands. Any unmatched request throws immediately.
- `fetch.ts` provides scoped fetch replacement, ordered request expectations,
  request capture, and JSON/error response builders.
- `dom-test-setup.ts` installs a shared jsdom window plus the browser globals
  and fallbacks required by React component tests. It also exposes controlled
  `ResizeObserver` inspection and triggering.
- `module-hooks.ts` registers Node module-resolution hooks for CSS and selected
  browser/framework-heavy imports. `syntax-highlighter-stub.tsx` is an internal
  target of those hooks.
- `workspace-query-fixture.ts` seeds a React Query client through the same query
  keys and history-cache shapes used by workspace and navigation code.
- `chat-thread-creation-mock.ts` normalizes chat-thread creation payloads for
  idempotency-aware unit and Playwright mocks while enforcing the workspace
  relationships that those mocks depend on.
- `*.test.ts` files verify the shared support layer itself.

## How it works

1. Unit-test launchers preload `fetch-guard.ts`, so network access is denied by
   default for the entire process.
2. A DOM-based test imports `@/test/dom-test-setup` before importing the
   component under test. The setup installs jsdom globals and restores clean
   DOM, storage, cookie, observer, and React Testing Library state after each
   test.
3. Tests install only the scoped fetch expectations, module hooks, or cached
   workspace data needed for their scenario.
4. Cleanup restores temporary fetch implementations and per-test browser state;
   specialized module hooks remain the caller's responsibility to deregister.

## Usage

Import helpers through the `@/test/...` alias from colocated unit tests. Use
`withExpectedFetch` when the sequence and shape of requests are part of the
contract; use `withMockFetch` only when a custom handler is genuinely clearer.
Both restore the previous global fetch when the callback settles.

DOM tests should import `@/test/dom-test-setup` for its side effects before the
module being exercised. Call `ensureCssModuleHooks()` for imports that transitively
load CSS, and register the optional `next/image` or syntax-highlighter stubs only
for tests that need them.

The workspace and chat-thread helpers intentionally build on production query
keys, cache serializers, and generated API types. Consumers should use their
exported installers and normalization functions rather than reproducing those
shapes in broad integration harnesses.

## Key invariants

- Unit tests must not reach the network: every request is covered by a scoped
  mock or expectation, and ordered expectations must all be consumed.
- The unit suite runs serially and shares process globals; scoped replacements
  must always be restored, including when a test throws.
- The DOM setup owns only the globals and prototype fallbacks it installs. It
  restores their captured descriptors between tests and closes jsdom after the
  test process completes.
- Chat-thread mock normalization mirrors only idempotency-relevant
  canonicalization and critical workspace relationships; it is not a second
  implementation of the backend's complete validation schema.
