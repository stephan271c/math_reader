import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";

import type { AnnotationAutosaveHandle } from "@/sections/pdf-viewer/adapter/types";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import {
  AnnotationAutosaveCoordinator,
  AnnotationRevisionConflictError,
  mergeAnnotationSnapshots,
  type AnnotationAutosaveClock,
  type AnnotationAutosaveReadPort,
  type AnnotationAutosaveSavePort,
} from "./annotation-autosave-coordinator";
import {
  emptyAnnotationSnapshot,
  type AnnotationSnapshot,
  type PersistedAnnotation,
} from "./annotation-snapshot";

const rect = {
  origin: { x: 1, y: 2 },
  size: { height: 4, width: 3 },
};

function annotation(id: string, contents: string): PersistedAnnotation {
  return {
    annotation: { contents, id, pageIndex: 0, rect, type: 9 },
  } as PersistedAnnotation;
}

function snapshot(
  annotations: PersistedAnnotation[],
  deletedAnnotationIds: string[] = [],
): AnnotationSnapshot {
  return {
    annotations,
    deleted_annotation_ids: deletedAnnotationIds,
    version: 1,
  };
}

test("three-way merge applies only semantic local changes by stable id", () => {
  const baseA = annotation("a", "base-a");
  const reorderedLocalA: PersistedAnnotation = {
    annotation: {
      type: 9,
      rect,
      pageIndex: 0,
      id: "a",
      contents: "base-a",
    },
  } as PersistedAnnotation;
  const merged = mergeAnnotationSnapshots(
    snapshot([
      baseA,
      annotation("b", "base-b"),
      annotation("locally-deleted", "base"),
    ]),
    snapshot([reorderedLocalA, annotation("b", "local-b")], ["source-deleted"]),
    snapshot([
      annotation("a", "remote-a"),
      annotation("b", "remote-b"),
      annotation("locally-deleted", "remote"),
      annotation("remote-only", "remote"),
      annotation("source-deleted", "remote"),
    ]),
  );

  assert.deepEqual(merged, {
    annotations: [
      annotation("a", "remote-a"),
      annotation("b", "local-b"),
      annotation("remote-only", "remote"),
    ],
    deleted_annotation_ids: ["source-deleted"],
    version: 1,
  });
});

class FakeClock implements AnnotationAutosaveClock {
  private next = 1;
  private timers = new Map<number, () => void>();
  cancel = (timer: number) => void this.timers.delete(timer);
  schedule = (callback: () => void, delayMs: number) => {
    assert.equal(delayMs, 900);
    const timer = this.next++;
    this.timers.set(timer, callback);
    return timer;
  };
  flush(): void {
    const entry = this.timers.entries().next().value;
    assert.ok(entry);
    this.timers.delete(entry[0]);
    entry[1]();
  }
}

async function waitFor(assertion: () => void): Promise<void> {
  let error: unknown;
  for (let index = 0; index < 100; index += 1) {
    try {
      assertion();
      return;
    } catch (caught) {
      error = caught;
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }
  throw error;
}

function harness({
  read,
  save,
}: {
  read?: AnnotationAutosaveReadPort;
  save?: AnnotationAutosaveSavePort;
} = {}) {
  let backendId: string | null = "backend-1";
  let transportApiUrl = "http://api.test";
  const applied: AnnotationSnapshot[] = [];
  const serialized: AnnotationSnapshot[] = [];
  const failures: Array<{ type: string }> = [];
  let viewerSnapshot = emptyAnnotationSnapshot();
  let captureCount = 0;
  const handle: AnnotationAutosaveHandle = {
    applySnapshot: async (_viewerId, nextSnapshot) => {
      applied.push(nextSnapshot);
      viewerSnapshot = nextSnapshot;
    },
    captureSourceAnnotations: async () => void (captureCount += 1),
    resetDocument: () => undefined,
    serializeSnapshot: async () => {
      const nextSnapshot = serialized.at(-1);
      if (nextSnapshot) {
        viewerSnapshot = nextSnapshot;
        serialized.length = 0;
      }
      return viewerSnapshot;
    },
  };
  const identity: ViewerDocumentIdentityResolver = {
    backendDocumentIdForViewerId: () => backendId,
    isBackendDocumentOpen: (candidate) => candidate === backendId,
    openViewerDocumentIdForBackendId: (candidate) =>
      candidate === backendId ? "viewer-1" : null,
    viewerDocumentIdsForBackendId: (candidate) =>
      candidate === backendId ? ["viewer-1"] : [],
    viewerDocumentMatchesBackendDocumentId: (_viewer, candidate) =>
      candidate === backendId,
  };
  const reads: Array<{ backendDocumentId: string; etag?: string }> = [];
  const saves: Array<{
    expectedRevision: number;
    snapshot: AnnotationSnapshot;
  }> = [];
  const clock = new FakeClock();
  const coordinator = new AnnotationAutosaveCoordinator({
    clock,
    context: {
      annotationAutosavePort: {
        getAutosaveHandle: () => handle,
        registerFlushHandler: () => () => undefined,
      },
      transportApiUrl,
      viewerIdentity: identity,
    },
    initialOpenDocumentIds: ["viewer-1"],
    readAnnotations:
      read ??
      (async (input) => {
        reads.push({
          backendDocumentId: input.backendDocumentId,
          ...(input.etag ? { etag: input.etag } : {}),
        });
        return {
          etag: '"0"',
          status: "ok",
          value: { revision: 0, snapshot: emptyAnnotationSnapshot() },
        };
      }),
    reportFailure: (failure) => void failures.push(failure),
    saveAnnotations:
      save ??
      (async (input) => {
        saves.push({
          expectedRevision: input.expectedRevision,
          snapshot: input.snapshot,
        });
        return {
          etag: `"${input.expectedRevision + 1}"`,
          revision: input.expectedRevision + 1,
        };
      }),
  });
  return {
    applied,
    captureCount: () => captureCount,
    clock,
    coordinator,
    failures,
    reads,
    saves,
    serialized,
    viewerSnapshot: () => viewerSnapshot,
    setBackendId: (value: string | null) => {
      backendId = value;
      coordinator.reconcileContext({
        annotationAutosavePort: {
          getAutosaveHandle: () => handle,
          registerFlushHandler: () => () => undefined,
        },
        transportApiUrl,
        viewerIdentity: identity,
      });
    },
    setTransportApiUrl: (value: string) => {
      transportApiUrl = value;
      coordinator.reconcileContext({
        annotationAutosavePort: {
          getAutosaveHandle: () => handle,
          registerFlushHandler: () => () => undefined,
        },
        transportApiUrl,
        viewerIdentity: identity,
      });
    },
  };
}

test("open documents do not freeze an empty baseline before the viewer loaded event", async () => {
  const state = harness();
  await Promise.resolve();
  assert.equal(state.captureCount(), 0);
  assert.deepEqual(state.reads, []);

  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "loaded",
  });
  await waitFor(() => assert.equal(state.applied.length, 1));
  assert.equal(state.captureCount(), 1);
  assert.deepEqual(state.reads, [{ backendDocumentId: "backend-1" }]);
});

test("loaded viewer hydrates after a later backend identity remap", async () => {
  const state = harness();
  state.setBackendId(null);
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "loaded",
  });
  await Promise.resolve();
  assert.deepEqual(state.reads, []);

  state.setBackendId("backend-2");
  await waitFor(() => assert.equal(state.applied.length, 1));
  assert.deepEqual(state.reads, [{ backendDocumentId: "backend-2" }]);
});

test("configured transport replacement does not create a new annotation session", async () => {
  const state = harness();
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "loaded",
  });
  await waitFor(() => assert.equal(state.applied.length, 1));

  state.setTransportApiUrl("http://replacement-transport.test");
  await Promise.resolve();

  assert.deepEqual(state.reads, [{ backendDocumentId: "backend-1" }]);
  assert.equal(state.applied.length, 1);
});

test("autosave sends only the structured snapshot at the hydrated expected revision", async () => {
  const state = harness();
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "loaded",
  });
  await waitFor(() => assert.equal(state.applied.length, 1));
  const snapshot = {
    ...emptyAnnotationSnapshot(),
    deleted_annotation_ids: ["source-1"],
  };
  state.serialized.push(snapshot);

  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "update",
  });
  state.clock.flush();
  await waitFor(() => assert.equal(state.saves.length, 1));
  assert.deepEqual(state.saves[0], { expectedRevision: 0, snapshot });
});

test("explicit flush bypasses debounce and persists exactly once", async () => {
  const state = harness();
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "loaded",
  });
  await waitFor(() => assert.equal(state.applied.length, 1));
  const local = snapshot([annotation("local", "dirty")]);
  state.serialized.push(local);
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "update",
  });

  await state.coordinator.flushDocument("viewer-1");

  assert.deepEqual(state.saves, [{ expectedRevision: 0, snapshot: local }]);
  assert.throws(() => state.clock.flush());
});

test("flush coalesces with an in-flight save and persists the latest generation", async () => {
  let resolveFirst!: () => void;
  const saved: Array<{
    expectedRevision: number;
    snapshot: AnnotationSnapshot;
  }> = [];
  const state = harness({
    save: async ({ expectedRevision, snapshot: value }) => {
      saved.push({ expectedRevision, snapshot: value });
      if (saved.length === 1) {
        await new Promise<void>((resolve) => {
          resolveFirst = resolve;
        });
      }
      return {
        etag: `"${expectedRevision + 1}"`,
        revision: expectedRevision + 1,
      };
    },
  });
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "loaded",
  });
  await waitFor(() => assert.equal(state.applied.length, 1));
  const first = snapshot([annotation("local", "first")]);
  state.serialized.push(first);
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "update",
  });
  state.clock.flush();
  await waitFor(() => assert.equal(saved.length, 1));

  const latest = snapshot([annotation("local", "latest")]);
  state.serialized.push(latest);
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "update",
  });
  const flushed = state.coordinator.flushDocument("viewer-1");
  resolveFirst();
  await flushed;

  assert.deepEqual(saved, [
    { expectedRevision: 0, snapshot: first },
    { expectedRevision: 1, snapshot: latest },
  ]);
  assert.throws(() => state.clock.flush());
});

test("flush reports a current save failure and rejects the close boundary", async () => {
  const state = harness({
    save: async () => {
      throw new Error("disk full");
    },
  });
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "loaded",
  });
  await waitFor(() => assert.equal(state.applied.length, 1));
  state.serialized.push(snapshot([annotation("local", "unsaved")]));
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "update",
  });

  await assert.rejects(
    () => state.coordinator.flushDocument("viewer-1"),
    /disk full/,
  );
  assert.deepEqual(
    state.failures.map(({ type }) => type),
    ["save-failed"],
  );
});

test("revision conflict reloads canonical state once and does not overwrite or retry", async () => {
  let readCount = 0;
  let saveCount = 0;
  const canonical = emptyAnnotationSnapshot();
  const state = harness({
    read: async () => {
      readCount += 1;
      return {
        etag: `"${readCount - 1}"`,
        status: "ok",
        value: { revision: readCount - 1, snapshot: canonical },
      };
    },
    save: async ({ expectedRevision }) => {
      saveCount += 1;
      throw new AnnotationRevisionConflictError(1, expectedRevision);
    },
  });
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "loaded",
  });
  await waitFor(() => assert.equal(state.applied.length, 1));
  state.coordinator.markDirty("viewer-1");
  state.clock.flush();

  await waitFor(() => assert.equal(state.applied.length, 2));
  assert.equal(readCount, 2);
  assert.equal(saveCount, 1);
});

test("transient and hydration events never schedule persistence", async () => {
  const state = harness();
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "loaded",
  });
  await waitFor(() => assert.equal(state.applied.length, 1));
  state.coordinator.handleAnnotationEvent({
    annotation: { custom: { transient: true } },
    documentId: "viewer-1",
    type: "create",
  });
  await Promise.resolve();
  assert.deepEqual(state.saves, []);
});

test("close and reopen reuses the cached snapshot through an exact ETag 304", async () => {
  const requestedEtags: Array<string | undefined> = [];
  const state = harness({
    read: async ({ etag }) => {
      requestedEtags.push(etag);
      if (etag) return { etag, status: "not-modified" };
      return {
        etag: '"0"',
        status: "ok",
        value: { revision: 0, snapshot: emptyAnnotationSnapshot() },
      };
    },
  });
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "loaded",
  });
  await waitFor(() => assert.equal(state.applied.length, 1));
  state.coordinator.reconcileOpenDocuments([]);
  state.coordinator.reconcileOpenDocuments(["viewer-1"]);
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "loaded",
  });
  await waitFor(() => assert.equal(state.applied.length, 2));
  assert.deepEqual(requestedEtags, [undefined, '"0"']);
});

test("closing during hydration aborts ownership and ignores the late snapshot", async () => {
  let resolveRead!: (
    value: Awaited<ReturnType<AnnotationAutosaveReadPort>>,
  ) => void;
  let observedSignal: AbortSignal | undefined;
  const state = harness({
    read: ({ signal }) => {
      observedSignal = signal;
      return new Promise((resolve) => {
        resolveRead = resolve;
      });
    },
  });
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "loaded",
  });
  await waitFor(() => assert.ok(observedSignal));
  state.coordinator.reconcileOpenDocuments([]);
  assert.equal(observedSignal?.aborted, true);
  resolveRead({
    etag: '"0"',
    status: "ok",
    value: { revision: 0, snapshot: emptyAnnotationSnapshot() },
  });
  await Promise.resolve();
  assert.deepEqual(state.applied, []);
});

test("backend identity remap aborts in-flight hydration and starts the replacement", async () => {
  let resolveFirst!: (
    value: Awaited<ReturnType<AnnotationAutosaveReadPort>>,
  ) => void;
  let firstSignal: AbortSignal | undefined;
  const readIds: string[] = [];
  const state = harness({
    read: ({ backendDocumentId, signal }) => {
      readIds.push(backendDocumentId);
      if (backendDocumentId === "backend-1") {
        firstSignal = signal;
        return new Promise((resolve) => {
          resolveFirst = resolve;
        });
      }
      return Promise.resolve({
        etag: '"0"',
        status: "ok" as const,
        value: { revision: 0, snapshot: emptyAnnotationSnapshot() },
      });
    },
  });
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "loaded",
  });
  await waitFor(() => assert.ok(firstSignal));
  state.setBackendId("backend-2");
  await waitFor(() => assert.deepEqual(readIds, ["backend-1", "backend-2"]));
  assert.equal(firstSignal?.aborted, true);
  await waitFor(() => assert.equal(state.applied.length, 1));
  resolveFirst({
    etag: '"0"',
    status: "ok",
    value: { revision: 0, snapshot: emptyAnnotationSnapshot() },
  });
  await Promise.resolve();
  assert.equal(state.applied.length, 1);
});

test("initial hydration merges a quick local edit without erasing remote-only annotations", async () => {
  let resolveRead!: (
    value: Awaited<ReturnType<AnnotationAutosaveReadPort>>,
  ) => void;
  const state = harness({
    read: () =>
      new Promise((resolve) => {
        resolveRead = resolve;
      }),
  });
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "loaded",
  });
  await Promise.resolve();
  const local = annotation("local-new", "local");
  const remote = annotation("remote-only", "remote");
  state.serialized.push(snapshot([local]));
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "update",
  });
  resolveRead({
    etag: '"0"',
    status: "ok",
    value: { revision: 0, snapshot: snapshot([remote]) },
  });
  const merged = snapshot([remote, local]);
  await waitFor(() => assert.deepEqual(state.applied, [merged]));
  await waitFor(() => {
    state.clock.flush();
  });
  await waitFor(() => assert.equal(state.saves.length, 1));
  assert.deepEqual(state.saves[0], {
    expectedRevision: 0,
    snapshot: merged,
  });
});

test("conflict replay merges local changes and deletion over remote-only state once", async () => {
  let readCount = 0;
  let resolveConflictRead!: (
    value: Awaited<ReturnType<AnnotationAutosaveReadPort>>,
  ) => void;
  let saveCount = 0;
  const base = snapshot([
    annotation("changed", "base"),
    annotation("deleted", "base"),
  ]);
  const firstLocal = snapshot([annotation("changed", "local")]);
  const latestLocal = snapshot([
    annotation("changed", "local"),
    annotation("local-new", "local"),
  ]);
  const remote = snapshot([
    annotation("changed", "remote"),
    annotation("deleted", "remote"),
    annotation("remote-only", "remote"),
  ]);
  const merged = snapshot([
    annotation("changed", "local"),
    annotation("remote-only", "remote"),
    annotation("local-new", "local"),
  ]);
  const state = harness({
    read: () => {
      readCount += 1;
      if (readCount === 1) {
        return Promise.resolve({
          etag: '"0"',
          status: "ok" as const,
          value: { revision: 0, snapshot: base },
        });
      }
      return new Promise((resolve) => {
        resolveConflictRead = resolve;
      });
    },
    save: async ({ expectedRevision }) => {
      saveCount += 1;
      if (saveCount === 1) {
        throw new AnnotationRevisionConflictError(1, expectedRevision);
      }
      return { etag: '"2"', revision: 2 };
    },
  });
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "loaded",
  });
  await waitFor(() => assert.equal(state.applied.length, 1));
  state.serialized.push(firstLocal);
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "update",
  });
  state.clock.flush();
  await waitFor(() => assert.equal(readCount, 2));
  state.serialized.push(latestLocal);
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "update",
  });
  resolveConflictRead({
    etag: '"1"',
    status: "ok",
    value: { revision: 1, snapshot: remote },
  });
  await waitFor(() => assert.deepEqual(state.applied.at(-1), merged));
  await waitFor(() => {
    state.clock.flush();
  });
  await waitFor(() => assert.equal(saveCount, 2));
  assert.deepEqual(state.viewerSnapshot(), merged);
  assert.deepEqual(
    state.failures.map(({ type }) => type),
    ["revision-conflict"],
  );
});

test("a conflict replay that conflicts again is surfaced without a retry loop", async () => {
  let readCount = 0;
  let saveCount = 0;
  const state = harness({
    read: async () => {
      const revision = readCount++;
      return {
        etag: `"${revision}"`,
        status: "ok",
        value: {
          revision,
          snapshot: snapshot([annotation("remote", `revision-${revision}`)]),
        },
      };
    },
    save: async ({ expectedRevision }) => {
      saveCount += 1;
      throw new AnnotationRevisionConflictError(
        expectedRevision + 1,
        expectedRevision,
      );
    },
  });
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "loaded",
  });
  await waitFor(() => assert.equal(state.applied.length, 1));
  state.serialized.push(
    snapshot([
      annotation("remote", "revision-0"),
      annotation("local", "local"),
    ]),
  );
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "create",
  });
  state.clock.flush();
  await waitFor(() => assert.equal(readCount, 2));
  await waitFor(() => state.clock.flush());
  await waitFor(() => assert.equal(saveCount, 2));
  await waitFor(() => assert.equal(readCount, 3));
  await waitFor(() => assert.equal(state.failures.length, 2));
  assert.throws(() => state.clock.flush());
  assert.deepEqual(
    state.failures.map(({ type }) => type),
    ["revision-conflict", "revision-conflict"],
  );
});

test("conflict refetch failure keeps local state visible and reports a failed save", async () => {
  let readCount = 0;
  const local = snapshot([annotation("local", "unsaved")]);
  const state = harness({
    read: async () => {
      if (readCount++ === 0) {
        return {
          etag: '"0"',
          status: "ok",
          value: { revision: 0, snapshot: emptyAnnotationSnapshot() },
        };
      }
      throw new Error("conflict refetch failed");
    },
    save: async ({ expectedRevision }) => {
      throw new AnnotationRevisionConflictError(1, expectedRevision);
    },
  });
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "loaded",
  });
  await waitFor(() => assert.equal(state.applied.length, 1));
  state.serialized.push(local);
  state.coordinator.handleAnnotationEvent({
    documentId: "viewer-1",
    type: "create",
  });
  state.clock.flush();
  await waitFor(() =>
    assert.deepEqual(
      state.failures.map(({ type }) => type),
      ["save-failed"],
    ),
  );
  assert.deepEqual(state.viewerSnapshot(), local);
  assert.throws(() => state.clock.flush());
});
