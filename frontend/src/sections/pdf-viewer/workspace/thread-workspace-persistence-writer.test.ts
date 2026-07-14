import assert from "node:assert/strict";
import { test } from "node:test";

import type {
  ChatThreadWorkspaceStateUpdateForApi,
  UpdateChatThreadWorkspaceStateResponseForApi,
} from "@/lib/api/chat";
import {
  THREAD_WORKSPACE_PATCH_DEBOUNCE_MS,
  ThreadWorkspacePersistenceWriter,
  type ThreadWorkspaceOrdinaryFailure,
  type ThreadWorkspacePatchErrorResolution,
  type ThreadWorkspacePersistenceClock,
  type ThreadWorkspacePersistencePorts,
  type ThreadWorkspacePersistenceScope,
} from "./thread-workspace-persistence-writer";

function deferred<T>() {
  let reject!: (error: unknown) => void;
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    reject = rejectPromise;
    resolve = resolvePromise;
  });
  return { promise, reject, resolve };
}

class FakeClock implements ThreadWorkspacePersistenceClock {
  private nextTimer = 1;
  private readonly timers = new Map<number, () => void>();

  cancel = (timer: number): void => {
    this.timers.delete(timer);
  };

  schedule = (callback: () => void, delayMs: number): number => {
    assert.equal(delayMs, THREAD_WORKSPACE_PATCH_DEBOUNCE_MS);
    const timer = this.nextTimer++;
    this.timers.set(timer, callback);
    return timer;
  };

  flushNext(): boolean {
    const entry = this.timers.entries().next().value;
    if (!entry) return false;
    const [timer, callback] = entry;
    this.timers.delete(timer);
    callback();
    return true;
  }

  get size(): number {
    return this.timers.size;
  }
}

const SCOPE_A: ThreadWorkspacePersistenceScope = {
  apiUrl: "http://api-a.test",
  hydrationScopeKey: "api-a:project-a:thread-a",
  projectId: "project-a",
  threadId: "thread-a",
};

const SCOPE_B: ThreadWorkspacePersistenceScope = {
  apiUrl: "http://api-b.test",
  hydrationScopeKey: "api-b:project-b:thread-b",
  projectId: "project-b",
  threadId: "thread-b",
};

function payload(page: number): ChatThreadWorkspaceStateUpdateForApi {
  return {
    activeDocumentId: "doc-1",
    openDocumentIds: ["doc-1"],
    pageByDocumentId: { "doc-1": page },
  };
}

function response(page: number): UpdateChatThreadWorkspaceStateResponseForApi {
  return { ...payload(page), schemaVersion: 1 };
}

type RequestAttempt = {
  deferred: ReturnType<
    typeof deferred<UpdateChatThreadWorkspaceStateResponseForApi>
  >;
  payload: ChatThreadWorkspaceStateUpdateForApi;
  scope: ThreadWorkspacePersistenceScope;
  signal: AbortSignal;
};

function createHarness({
  resolveRecoverableError = () => ({ recoverable: false }),
}: {
  resolveRecoverableError?: ThreadWorkspacePersistencePorts["resolveRecoverableError"];
} = {}) {
  const caches: Array<{
    scope: ThreadWorkspacePersistenceScope;
    workspaceState: UpdateChatThreadWorkspaceStateResponseForApi;
  }> = [];
  const clock = new FakeClock();
  const failures: ThreadWorkspaceOrdinaryFailure[] = [];
  const logs: Array<{ error: unknown; message: string }> = [];
  const requests: RequestAttempt[] = [];
  const writer = new ThreadWorkspacePersistenceWriter({
    clock,
    installCache: (input) => caches.push(input),
    logError: (message, error) => logs.push({ error, message }),
    patch: ({ payload: requestPayload, scope, signal }) => {
      const requestDeferred =
        deferred<UpdateChatThreadWorkspaceStateResponseForApi>();
      requests.push({
        deferred: requestDeferred,
        payload: requestPayload,
        scope,
        signal,
      });
      return requestDeferred.promise;
    },
    reportOrdinaryFailure: (failure) => failures.push(failure),
    resolveRecoverableError,
  });
  writer.setScope(SCOPE_A);
  return { caches, clock, failures, logs, requests, writer };
}

async function waitFor(check: () => void): Promise<void> {
  for (let index = 0; index < 50; index += 1) {
    try {
      check();
      return;
    } catch {
      await new Promise<void>((resolve) => setImmediate(resolve));
    }
  }
  check();
}

test("idle debounce keeps the latest payload and suppresses a successful duplicate", async () => {
  const harness = createHarness();
  harness.writer.offerPayload(payload(1));
  harness.writer.offerPayload(payload(2));
  harness.writer.offerPayload(payload(2));
  assert.equal(harness.clock.size, 1);

  assert.equal(harness.clock.flushNext(), true);
  assert.deepEqual(
    harness.requests.map((request) => request.payload),
    [payload(2)],
  );
  harness.requests[0].deferred.resolve(response(2));
  await waitFor(() => assert.equal(harness.caches.length, 1));

  harness.writer.offerPayload(payload(2));
  assert.equal(harness.clock.size, 0);
  assert.equal(harness.requests.length, 1);
});

test("same-scope changes do not abort an active request and retain only the newest payload", async () => {
  const harness = createHarness();
  harness.writer.offerPayload(payload(1));
  harness.clock.flushNext();
  assert.equal(harness.requests.length, 1);

  harness.writer.offerPayload(payload(2));
  harness.writer.offerPayload(payload(3));
  assert.equal(harness.requests[0].signal.aborted, false);
  assert.equal(harness.clock.size, 0);

  harness.requests[0].deferred.resolve(response(1));
  await waitFor(() => assert.equal(harness.clock.size, 1));
  harness.clock.flushNext();
  assert.deepEqual(
    harness.requests.map((request) => request.payload),
    [payload(1), payload(3)],
  );
  harness.requests[1].deferred.resolve(response(3));
  await waitFor(() => assert.equal(harness.caches.length, 2));
});

test("returning to the active payload clears a stale queued change", async () => {
  const harness = createHarness();
  harness.writer.offerPayload(payload(1));
  harness.clock.flushNext();
  harness.writer.offerPayload(payload(2));
  harness.writer.offerPayload(payload(1));

  harness.requests[0].deferred.resolve(response(1));
  await waitFor(() => assert.equal(harness.caches.length, 1));
  assert.equal(harness.clock.size, 0);
  assert.equal(harness.requests.length, 1);
});

test("success installs attempt-owned cache state before admitting its queued follow-up", async () => {
  const events: string[] = [];
  const firstRequest = deferred<UpdateChatThreadWorkspaceStateResponseForApi>();
  const clock = new FakeClock();
  let requestCount = 0;
  const writer = new ThreadWorkspacePersistenceWriter({
    clock,
    installCache: ({ scope }) => events.push(`cache:${scope.threadId}`),
    logError: () => undefined,
    patch: async ({ scope }) => {
      requestCount += 1;
      events.push(`request:${scope.threadId}:${requestCount}`);
      if (requestCount === 1) return await firstRequest.promise;
      return response(2);
    },
    reportOrdinaryFailure: () => undefined,
    resolveRecoverableError: () => ({ recoverable: false }),
  });
  writer.setScope(SCOPE_A);
  writer.offerPayload(payload(1));
  clock.flushNext();
  writer.offerPayload(payload(2));
  firstRequest.resolve(response(1));

  await waitFor(() => assert.equal(clock.size, 1));
  assert.deepEqual(events, ["request:thread-a:1", "cache:thread-a"]);
  clock.flushNext();
  await waitFor(() => assert.equal(events.length, 4));
  assert.deepEqual(events, [
    "request:thread-a:1",
    "cache:thread-a",
    "request:thread-a:2",
    "cache:thread-a",
  ]);
});

test("recoverable rejection suppresses unchanged content but admits changed content", async () => {
  const recoverableErrors: unknown[] = [];
  const harness = createHarness({
    resolveRecoverableError: ({ error }) => {
      recoverableErrors.push(error);
      return { recoverable: true };
    },
  });
  const rejection = new Error("invalid workspace");
  harness.writer.offerPayload(payload(1));
  harness.clock.flushNext();
  harness.requests[0].deferred.reject(rejection);
  await waitFor(() => assert.deepEqual(recoverableErrors, [rejection]));

  harness.writer.offerPayload(payload(1));
  assert.equal(harness.clock.size, 0);
  harness.writer.offerPayload(payload(2));
  assert.equal(harness.clock.size, 1);
  assert.deepEqual(harness.failures, []);
});

test("ordinary failure reports once without retrying until content changes", async () => {
  const harness = createHarness();
  const rejection = new Error("network failed");
  harness.writer.offerPayload(payload(1));
  harness.clock.flushNext();
  harness.requests[0].deferred.reject(rejection);
  await waitFor(() => assert.equal(harness.failures.length, 1));

  harness.writer.offerPayload(payload(1));
  harness.writer.offerPayload(payload(1));
  assert.equal(harness.clock.size, 0);
  assert.equal(harness.requests.length, 1);
  assert.equal(harness.failures[0].type, "ordinary");
  assert.equal(harness.failures[0].error, rejection);

  harness.writer.offerPayload(payload(2));
  assert.equal(harness.clock.size, 1);

  const queued = createHarness();
  queued.writer.offerPayload(payload(1));
  queued.clock.flushNext();
  queued.writer.offerPayload(payload(2));
  queued.requests[0].deferred.reject(new Error("failed older payload"));
  await waitFor(() => assert.equal(queued.clock.size, 1));
  queued.clock.flushNext();
  assert.deepEqual(
    queued.requests.map((request) => request.payload),
    [payload(1), payload(2)],
  );
});

test("current 404 disables only its scope", async () => {
  const harness = createHarness({
    resolveRecoverableError: () => ({
      disableThreadPatchForScope: true,
      recoverable: true,
    }),
  });
  harness.writer.offerPayload(payload(1));
  harness.clock.flushNext();
  harness.requests[0].deferred.reject(new Error("not found"));
  await new Promise<void>((resolve) => setImmediate(resolve));

  harness.writer.offerPayload(payload(2));
  assert.equal(harness.clock.size, 0);
  harness.writer.setScope(SCOPE_B);
  harness.writer.offerPayload(payload(2));
  assert.equal(harness.clock.size, 1);
});

test("scope replacement retires before abort and stale settlement cannot install cache", async () => {
  const harness = createHarness();
  harness.writer.offerPayload(payload(1));
  harness.clock.flushNext();
  const staleRequest = harness.requests[0];

  harness.writer.setScope(SCOPE_B);
  assert.equal(staleRequest.signal.aborted, true);
  staleRequest.deferred.resolve(response(1));
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.deepEqual(harness.caches, []);

  harness.writer.offerPayload(payload(2));
  harness.clock.flushNext();
  assert.equal(harness.requests.length, 2);
  assert.deepEqual(harness.requests[1].scope, SCOPE_B);
  harness.requests[1].deferred.reject(new Error("new-scope failure"));
  await waitFor(() => assert.equal(harness.failures.length, 1));
  assert.deepEqual(harness.failures[0].scope, SCOPE_B);

  const staleFailure = createHarness();
  staleFailure.writer.offerPayload(payload(1));
  staleFailure.clock.flushNext();
  staleFailure.writer.setScope(SCOPE_B);
  staleFailure.requests[0].deferred.reject(new Error("stale failure"));
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.deepEqual(staleFailure.failures, []);
  assert.deepEqual(staleFailure.logs, []);
});

test("scope replacement during recoverable reconciliation prevents stale suppression, disablement, and later effects", async () => {
  const reconciliation = deferred<void>();
  const laterEffects: string[] = [];
  const currentness: { check: (() => boolean) | null } = { check: null };
  const harness = createHarness({
    resolveRecoverableError: async ({ isCurrent }) => {
      currentness.check = isCurrent;
      await reconciliation.promise;
      if (isCurrent()) laterEffects.push("toast");
      return {
        disableThreadPatchForScope: true,
        recoverable: true,
      } satisfies ThreadWorkspacePatchErrorResolution;
    },
  });
  harness.writer.offerPayload(payload(1));
  harness.clock.flushNext();
  harness.requests[0].deferred.reject(new Error("not found"));
  await waitFor(() => assert.notEqual(currentness.check, null));
  assert.equal(currentness.check?.(), true);

  harness.writer.setScope(SCOPE_B);
  assert.equal(currentness.check?.(), false);
  reconciliation.resolve();
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.deepEqual(laterEffects, []);
  assert.deepEqual(harness.failures, []);
  assert.deepEqual(harness.caches, []);

  harness.writer.offerPayload(payload(1));
  assert.equal(harness.clock.size, 1);
  harness.clock.flushNext();
  assert.equal(harness.requests.length, 2);
  assert.deepEqual(harness.requests[1].scope, SCOPE_B);
});

test("an exact-scope seed suppresses only the seeded payload, including before the first offer", () => {
  const harness = createHarness();
  harness.writer.setScope(SCOPE_A, payload(1));
  harness.writer.offerPayload(payload(1));
  assert.equal(harness.clock.size, 0);

  harness.writer.offerPayload(payload(2));
  assert.equal(harness.clock.size, 1);
});

test("disposal clears debounce work, retires active work, and ignores settlement", async () => {
  const debounced = createHarness();
  debounced.writer.offerPayload(payload(1));
  debounced.writer.dispose();
  assert.equal(debounced.clock.size, 0);
  debounced.writer.offerPayload(payload(2));
  assert.equal(debounced.clock.size, 0);

  const active = createHarness();
  active.writer.offerPayload(payload(1));
  active.clock.flushNext();
  active.writer.dispose();
  assert.equal(active.requests[0].signal.aborted, true);
  active.requests[0].deferred.resolve(response(1));
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.deepEqual(active.caches, []);
});
