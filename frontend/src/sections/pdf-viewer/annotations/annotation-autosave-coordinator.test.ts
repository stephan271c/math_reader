import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";

import type { AnnotationAutosaveHandle } from "@/sections/pdf-viewer/adapter/types";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import {
  AnnotationAutosaveCoordinator,
  type AnnotationAutosaveClock,
  type AnnotationAutosaveContext,
  type AnnotationAutosaveFailure,
  type AnnotationAutosaveUploadPort,
} from "./annotation-autosave-coordinator";
import { createDeferred, waitFor } from "./autosave-test-utils";

class FakeClock implements AnnotationAutosaveClock {
  private nextTimer = 1;
  private readonly timers = new Map<number, () => void>();

  cancel = (timer: number): void => {
    this.timers.delete(timer);
  };

  schedule = (callback: () => void, delayMs: number): number => {
    assert.equal(delayMs, 900);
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

function createCoordinatorHarness({
  backendIds = { "doc-1": "backend-1" },
  handle,
  openIds = ["doc-1"],
  upload = async () => undefined,
}: {
  backendIds?: Record<string, string>;
  handle?: AnnotationAutosaveHandle | null;
  openIds?: string[];
  upload?: AnnotationAutosaveUploadPort;
} = {}) {
  const currentBackendIds = { ...backendIds };
  const failures: AnnotationAutosaveFailure[] = [];
  const clock = new FakeClock();
  const defaultHandle: AnnotationAutosaveHandle = {
    commitAnnotations: async () => undefined,
    exportAnnotatedPdf: async () => new ArrayBuffer(4),
  };
  let currentHandle = handle === undefined ? defaultHandle : handle;
  let apiUrl = "http://api.test";
  const viewerIdentity: ViewerDocumentIdentityResolver = {
    backendDocumentIdForViewerId: (viewerDocumentId) =>
      currentBackendIds[viewerDocumentId] ?? null,
    isBackendDocumentOpen: (backendDocumentId) =>
      Object.values(currentBackendIds).includes(backendDocumentId),
    openViewerDocumentIdForBackendId: (backendDocumentId) =>
      Object.entries(currentBackendIds).find(
        ([, candidate]) => candidate === backendDocumentId,
      )?.[0] ?? null,
    viewerDocumentIdsForBackendId: (backendDocumentId) =>
      Object.entries(currentBackendIds)
        .filter(([, candidate]) => candidate === backendDocumentId)
        .map(([viewerDocumentId]) => viewerDocumentId),
    viewerDocumentMatchesBackendDocumentId: (
      viewerDocumentId,
      backendDocumentId,
    ) => currentBackendIds[viewerDocumentId] === backendDocumentId,
  };
  const context = (): AnnotationAutosaveContext => ({
    annotationAutosavePort: {
      getAutosaveHandle: () => currentHandle,
    },
    apiUrl,
    viewerIdentity,
    withTransientHighlightsSuspended: async ({ run }) => await run(),
  });
  const coordinator = new AnnotationAutosaveCoordinator({
    clock,
    context: context(),
    initialOpenDocumentIds: openIds,
    reportFailure: (failure) => failures.push(failure),
    uploadAnnotatedPdf: upload,
  });

  return {
    clock,
    coordinator,
    failures,
    reconcile: () => coordinator.reconcileContext(context()),
    setApiUrl: (nextApiUrl: string) => {
      apiUrl = nextApiUrl;
      coordinator.reconcileContext(context());
    },
    setBackendId: (viewerDocumentId: string, backendDocumentId?: string) => {
      if (backendDocumentId) {
        currentBackendIds[viewerDocumentId] = backendDocumentId;
      } else {
        delete currentBackendIds[viewerDocumentId];
      }
      coordinator.reconcileContext(context());
    },
    setHandle: (nextHandle: AnnotationAutosaveHandle | null) => {
      currentHandle = nextHandle;
      coordinator.reconcileContext(context());
    },
  };
}

test("coordinator collapses debounce edits and current success stays clean", async () => {
  const uploads: string[] = [];
  const harness = createCoordinatorHarness({
    upload: async ({ backendDocumentId }) => {
      uploads.push(backendDocumentId);
    },
  });

  harness.coordinator.markDirty("doc-1");
  harness.coordinator.markDirty("doc-1");
  harness.coordinator.markDirty("doc-1");
  assert.equal(harness.clock.size, 1);
  assert.equal(harness.clock.flushNext(), true);
  await waitFor(() => assert.deepEqual(uploads, ["backend-1"]));
  assert.equal(harness.clock.size, 0);

  harness.reconcile();
  assert.equal(harness.clock.size, 0);
  assert.deepEqual(harness.failures, []);
});

test("coordinator admits one follow-up for all edits during a save", async () => {
  const firstUpload = createDeferred();
  let uploadCount = 0;
  const harness = createCoordinatorHarness({
    upload: async () => {
      uploadCount += 1;
      if (uploadCount === 1) await firstUpload.promise;
    },
  });

  harness.coordinator.markDirty("doc-1");
  harness.clock.flushNext();
  await waitFor(() => assert.equal(uploadCount, 1));
  harness.coordinator.markDirty("doc-1");
  harness.coordinator.markDirty("doc-1");
  harness.coordinator.markDirty("doc-1");
  assert.equal(harness.clock.size, 0);

  firstUpload.resolve();
  await waitFor(() => assert.equal(harness.clock.size, 1));
  harness.clock.flushNext();
  await waitFor(() => assert.equal(uploadCount, 2));
  assert.equal(harness.clock.size, 0);
});

test("coordinator saves independent documents concurrently", async () => {
  const pendingUploads = new Map<
    string,
    ReturnType<typeof createDeferred<void>>
  >();
  const started: string[] = [];
  const harness = createCoordinatorHarness({
    backendIds: { "doc-1": "backend-1", "doc-2": "backend-2" },
    openIds: ["doc-1", "doc-2"],
    upload: async ({ backendDocumentId }) => {
      started.push(backendDocumentId);
      const pending = createDeferred();
      pendingUploads.set(backendDocumentId, pending);
      await pending.promise;
    },
  });

  harness.coordinator.markDirty("doc-1");
  harness.coordinator.markDirty("doc-2");
  assert.equal(harness.clock.size, 2);
  harness.clock.flushNext();
  harness.clock.flushNext();
  await waitFor(() => assert.equal(started.length, 2));
  assert.deepEqual(new Set(started), new Set(["backend-1", "backend-2"]));

  pendingUploads.get("backend-1")?.resolve();
  pendingUploads.get("backend-2")?.resolve();
});

test("ordinary current failure stays unscheduled until a later edit", async () => {
  let shouldFail = true;
  let uploadCount = 0;
  const harness = createCoordinatorHarness({
    upload: async () => {
      uploadCount += 1;
      if (shouldFail) throw new Error("save failed");
    },
  });

  harness.coordinator.markDirty("doc-1");
  harness.clock.flushNext();
  await waitFor(() => assert.equal(harness.failures.length, 1));
  assert.equal(harness.clock.size, 0);
  harness.reconcile();
  assert.equal(harness.clock.size, 0);

  shouldFail = false;
  harness.coordinator.markDirty("doc-1");
  assert.equal(harness.clock.size, 1);
  harness.clock.flushNext();
  await waitFor(() => assert.equal(uploadCount, 2));
});

test("a current AbortError-shaped failure is reported", async () => {
  const abortError = new DOMException("request failed", "AbortError");
  const harness = createCoordinatorHarness({
    upload: async () => {
      throw abortError;
    },
  });

  harness.coordinator.markDirty("doc-1");
  harness.clock.flushNext();
  await waitFor(() => assert.equal(harness.failures.length, 1));
  assert.equal(harness.failures[0]?.error, abortError);
  assert.equal(harness.clock.size, 0);
});

test("missing identity waits, then reconciliation schedules exactly once", async () => {
  let uploadCount = 0;
  const harness = createCoordinatorHarness({
    backendIds: {},
    upload: async () => {
      uploadCount += 1;
    },
  });

  harness.coordinator.markDirty("doc-1");
  assert.equal(harness.clock.size, 0);
  harness.setBackendId("doc-1", "backend-1");
  assert.equal(harness.clock.size, 1);
  harness.reconcile();
  assert.equal(harness.clock.size, 1);
  harness.clock.flushNext();
  await waitFor(() => assert.equal(uploadCount, 1));
});

test("unavailable capability is inert and a new edit recovers after it appears", async () => {
  let uploadCount = 0;
  const handle: AnnotationAutosaveHandle = {
    commitAnnotations: async () => undefined,
    exportAnnotatedPdf: async () => new ArrayBuffer(4),
  };
  const harness = createCoordinatorHarness({
    handle: null,
    upload: async () => {
      uploadCount += 1;
    },
  });

  harness.coordinator.markDirty("doc-1");
  assert.equal(harness.clock.size, 0);
  harness.setHandle(handle);
  assert.equal(harness.clock.size, 0);
  harness.coordinator.markDirty("doc-1");
  assert.equal(harness.clock.size, 1);
  harness.clock.flushNext();
  await waitFor(() => assert.equal(uploadCount, 1));
});

test("API remap retires old ownership before abort and saves only to new target", async () => {
  const firstUpload = createDeferred();
  const targets: string[] = [];
  const signals: AbortSignal[] = [];
  const harness = createCoordinatorHarness({
    upload: async ({ apiUrl, signal }) => {
      targets.push(apiUrl);
      signals.push(signal);
      if (targets.length === 1) await firstUpload.promise;
    },
  });

  harness.coordinator.markDirty("doc-1");
  harness.clock.flushNext();
  await waitFor(() => assert.equal(targets.length, 1));
  harness.setApiUrl("http://api.next");
  assert.equal(signals[0]?.aborted, true);
  assert.equal(harness.clock.size, 1);
  firstUpload.reject(new DOMException("aborted", "AbortError"));
  harness.clock.flushNext();
  await waitFor(() => assert.equal(targets.length, 2));
  assert.deepEqual(targets, ["http://api.test", "http://api.next"]);
  assert.deepEqual(harness.failures, []);
});

test("backend remap retries against only the newly captured backend target", async () => {
  const firstUpload = createDeferred();
  const targets: string[] = [];
  const signals: AbortSignal[] = [];
  const harness = createCoordinatorHarness({
    upload: async ({ backendDocumentId, signal }) => {
      targets.push(backendDocumentId);
      signals.push(signal);
      if (targets.length === 1) await firstUpload.promise;
    },
  });

  harness.coordinator.markDirty("doc-1");
  harness.clock.flushNext();
  await waitFor(() => assert.equal(targets.length, 1));
  harness.setBackendId("doc-1", "backend-2");
  assert.equal(signals[0]?.aborted, true);
  assert.equal(harness.clock.size, 1);
  firstUpload.resolve();
  harness.clock.flushNext();
  await waitFor(() => assert.equal(targets.length, 2));
  assert.deepEqual(targets, ["backend-1", "backend-2"]);
  assert.deepEqual(harness.failures, []);
});

test("close and dispose cancel owned work without stale reports", async () => {
  const upload = createDeferred();
  const signals: AbortSignal[] = [];
  const harness = createCoordinatorHarness({
    upload: async ({ signal }) => {
      signals.push(signal);
      await upload.promise;
    },
  });

  harness.coordinator.markDirty("doc-1");
  harness.clock.flushNext();
  await waitFor(() => assert.equal(signals.length, 1));
  harness.coordinator.reconcileOpenDocuments([]);
  assert.equal(signals[0]?.aborted, true);
  upload.reject(new DOMException("aborted", "AbortError"));
  await Promise.resolve();
  assert.deepEqual(harness.failures, []);

  harness.coordinator.dispose();
  harness.coordinator.markDirty("doc-1");
  assert.equal(harness.clock.size, 0);
});
