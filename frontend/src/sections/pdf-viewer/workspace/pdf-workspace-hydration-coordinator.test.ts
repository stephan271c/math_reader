import assert from "node:assert/strict";
import { test } from "node:test";

import type { DocumentRead } from "@/lib/backend-api";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { documentFixture } from "@/sections/pdf-viewer/test-utils";
import type { OpenDocumentOptions } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import {
  getPdfWorkspaceHydrationServerSnapshot,
  IDLE_PDF_WORKSPACE_HYDRATION_STATUS,
  PdfWorkspaceHydrationCoordinator,
  type PdfWorkspaceHydrationDesiredState,
  type PdfWorkspaceHydrationFailure,
  type PdfWorkspaceHydrationTarget,
} from "./pdf-workspace-hydration-coordinator";
import { derivePdfWorkspaceHydrationDesiredState } from "./use-project-document-hydration";

function deferred() {
  let resolve!: () => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<void>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, reject, resolve };
}

function hydrationTarget({
  activeDocumentId,
  documentIds,
  pages = {},
  scopeKey,
  thread = true,
}: {
  activeDocumentId: string | null;
  documentIds: string[];
  pages?: Record<string, number>;
  scopeKey: string;
  thread?: boolean;
}): PdfWorkspaceHydrationTarget {
  const desiredState = derivePdfWorkspaceHydrationDesiredState({
    apiUrl: "http://api.test",
    hasDocumentIdsQuery: false,
    hydrationScopeKey: scopeKey,
    isReady: true,
    persistedWorkspace: {
      activeDocumentId,
      openDocumentIds: documentIds,
      pageByDocumentId: pages,
      updatedAt: "",
    },
    projectDocuments: documentIds.map(documentFixture),
    projectDocumentsLoaded: true,
    projectId: "project-1",
    selectedDocumentIds: [],
    threadId: thread ? scopeKey : null,
  });
  assert.equal(desiredState.kind, "target");
  return desiredState as PdfWorkspaceHydrationTarget;
}

type CommandOverrides = {
  activate?: (documentId: string) => void;
  close?: (documentId: string) => Promise<void>;
  open?: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
};

function createHarness(
  initialState: ViewerState = {
    activeDocumentId: null,
    documents: {},
    openDocumentIds: [],
  },
  initialPages: Record<string, number> = {},
  overrides: CommandOverrides = {},
) {
  let viewerState = initialState;
  let currentPageByDocument = initialPages;
  const events: string[] = [];
  const failures: PdfWorkspaceHydrationFailure[] = [];

  const closeDefault = async (viewerDocumentId: string) => {
    const { [viewerDocumentId]: _closed, ...documents } = viewerState.documents;
    const openDocumentIds = viewerState.openDocumentIds.filter(
      (documentId) => documentId !== viewerDocumentId,
    );
    viewerState = {
      activeDocumentId:
        viewerState.activeDocumentId === viewerDocumentId
          ? (openDocumentIds[0] ?? null)
          : viewerState.activeDocumentId,
      documents,
      openDocumentIds,
    };
    const { [viewerDocumentId]: _page, ...remainingPages } =
      currentPageByDocument;
    currentPageByDocument = remainingPages;
  };
  const openDefault = async (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => {
    viewerState = {
      ...viewerState,
      documents: {
        ...viewerState.documents,
        [document.id]: createProjectViewerDocumentSnapshot({
          id: document.id,
          name: document.title,
          status: "loaded",
          error: null,
        }),
      },
      openDocumentIds: viewerState.openDocumentIds.includes(document.id)
        ? viewerState.openDocumentIds
        : [...viewerState.openDocumentIds, document.id],
    };
    if (options?.initialPageNumber !== undefined) {
      currentPageByDocument = {
        ...currentPageByDocument,
        [document.id]: options.initialPageNumber,
      };
    }
  };

  const coordinator = new PdfWorkspaceHydrationCoordinator({
    activateDocument: (documentId) => {
      events.push(`activate:${documentId}`);
      if (overrides.activate) {
        overrides.activate(documentId);
      } else {
        viewerState = { ...viewerState, activeDocumentId: documentId };
      }
    },
    backendDocumentIdForViewerId: (viewerDocumentId) => {
      const document = viewerState.documents[viewerDocumentId];
      return document?.source === "project" ? document.backendDocumentId : null;
    },
    closeDocument: async (documentId) => {
      events.push(`close:${documentId}`);
      await (overrides.close?.(documentId) ?? closeDefault(documentId));
    },
    getViewerSnapshot: () => ({ viewerState, currentPageByDocument }),
    openDocument: async (document, options) => {
      events.push(
        `open:${document.id}:${options?.initialPageNumber ?? "none"}`,
      );
      await (overrides.open?.(document, options) ??
        openDefault(document, options));
    },
    openViewerDocumentIdForBackendId: (backendDocumentId) =>
      viewerState.openDocumentIds.find((viewerDocumentId) => {
        const document = viewerState.documents[viewerDocumentId];
        return (
          document?.source === "project" &&
          document.backendDocumentId === backendDocumentId
        );
      }) ?? null,
    reportFailure: (failure) => failures.push(failure),
  });

  return {
    coordinator,
    events,
    failures,
    getPages: () => currentPageByDocument,
    getViewerState: () => viewerState,
    installProjectDocument: async (
      document: DocumentRead,
      options?: OpenDocumentOptions,
    ) => openDefault(document, options),
    removeDocument: closeDefault,
  };
}

async function waitForStatus(
  coordinator: PdfWorkspaceHydrationCoordinator,
  status: "failed" | "hydrated",
) {
  for (let index = 0; index < 50; index += 1) {
    if (coordinator.getSnapshot().status === status) return;
    await new Promise<void>((resolve) => setImmediate(resolve));
  }
  assert.fail(`Coordinator did not reach ${status}.`);
}

test("simple project hydration opens, restores the page, and activates", async () => {
  const harness = createHarness();
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-a",
      documentIds: ["doc-a"],
      pages: { "doc-a": 7 },
      scopeKey: "project",
      thread: false,
    }),
  );

  await waitForStatus(harness.coordinator, "hydrated");
  assert.deepEqual(harness.events, ["open:doc-a:7", "activate:doc-a"]);
  assert.equal(harness.getPages()["doc-a"], 7);
  assert.equal(harness.getViewerState().activeDocumentId, "doc-a");
});

test("thread reconciliation closes extras before open and activation", async () => {
  const harness = createHarness({
    activeDocumentId: "stale",
    openDocumentIds: ["stale", "local"],
    documents: {
      stale: createProjectViewerDocumentSnapshot({
        id: "stale",
        name: "Stale.pdf",
        status: "loaded",
        error: null,
      }),
      local: createLocalUploadViewerDocumentSnapshot({
        viewerId: "local",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
    },
  });
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-a",
      documentIds: ["doc-a"],
      scopeKey: "thread",
    }),
  );

  await waitForStatus(harness.coordinator, "hydrated");
  assert.deepEqual(harness.events, [
    "close:stale",
    "close:local",
    "open:doc-a:none",
    "activate:doc-a",
  ]);
});

test("already-satisfied target avoids close and open churn", async () => {
  const harness = createHarness(
    {
      activeDocumentId: "doc-a",
      openDocumentIds: ["doc-a"],
      documents: {
        "doc-a": createProjectViewerDocumentSnapshot({
          id: "doc-a",
          name: "A.pdf",
          status: "loaded",
          error: null,
        }),
      },
    },
    { "doc-a": 3 },
  );
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-a",
      documentIds: ["doc-a"],
      pages: { "doc-a": 3 },
      scopeKey: "thread",
    }),
  );
  await waitForStatus(harness.coordinator, "hydrated");
  assert.deepEqual(harness.events, []);
});

test("an open target change coalesces to the latest and stale target cannot publish", async () => {
  const pendingOpen = deferred();
  const harness = createHarness(
    undefined,
    {},
    {
      open: async (document, options) => {
        if (document.id === "doc-a") {
          await pendingOpen.promise;
        }
        await harness.installProjectDocument(document, options);
      },
    },
  );
  const published: string[] = [];
  harness.coordinator.subscribe(() => {
    const snapshot = harness.coordinator.getSnapshot();
    if (snapshot.status === "hydrated") published.push(snapshot.targetKey);
  });
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-a",
      documentIds: ["doc-a"],
      scopeKey: "a",
    }),
  );
  await new Promise<void>((resolve) => setImmediate(resolve));
  const latest = hydrationTarget({
    activeDocumentId: "doc-c",
    documentIds: ["doc-c"],
    scopeKey: "c",
  });
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-b",
      documentIds: ["doc-b"],
      scopeKey: "b",
    }),
  );
  harness.coordinator.offerDesiredState(latest);
  pendingOpen.resolve();

  await waitForStatus(harness.coordinator, "hydrated");
  assert.deepEqual(harness.getViewerState().openDocumentIds, ["doc-c"]);
  assert.equal(harness.getViewerState().activeDocumentId, "doc-c");
  assert.deepEqual(published, [latest.targetKey]);
  assert.equal(harness.events.includes("open:doc-b:none"), false);
});

test("a pending newest scope invalidates an awaited old target", async () => {
  const pendingOpen = deferred();
  const harness = createHarness(
    undefined,
    {},
    {
      open: async (document, options) => {
        await pendingOpen.promise;
        await harness.installProjectDocument(document, options);
      },
    },
  );
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-a",
      documentIds: ["doc-a"],
      scopeKey: "a",
    }),
  );
  await new Promise<void>((resolve) => setImmediate(resolve));
  const pending: PdfWorkspaceHydrationDesiredState = {
    kind: "pending",
    hydrationScopeKey: "b",
  };
  harness.coordinator.offerDesiredState(pending);
  pendingOpen.resolve();
  await new Promise<void>((resolve) => setImmediate(resolve));

  assert.equal(harness.coordinator.getSnapshot().status, "idle");
  assert.equal(
    harness.events.some((event) => event.startsWith("activate:")),
    false,
  );
});

test("a target change during a pending close replans from actual viewer truth", async () => {
  const pendingClose = deferred();
  const harness = createHarness(
    {
      activeDocumentId: "stale",
      openDocumentIds: ["stale"],
      documents: {
        stale: createProjectViewerDocumentSnapshot({
          id: "stale",
          name: "Stale.pdf",
          status: "loaded",
          error: null,
        }),
      },
    },
    {},
    {
      close: async (documentId) => {
        await pendingClose.promise;
        await harness.removeDocument(documentId);
      },
    },
  );
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-a",
      documentIds: ["doc-a"],
      scopeKey: "a",
    }),
  );
  await new Promise<void>((resolve) => setImmediate(resolve));
  const latest = hydrationTarget({
    activeDocumentId: "doc-b",
    documentIds: ["doc-b"],
    scopeKey: "b",
  });
  harness.coordinator.offerDesiredState(latest);
  pendingClose.resolve();
  await waitForStatus(harness.coordinator, "hydrated");
  assert.deepEqual(harness.getViewerState().openDocumentIds, ["doc-b"]);
  assert.equal(harness.events.includes("open:doc-a:none"), false);
});

test("current unchanged failure reports once and requires explicit retry", async () => {
  const failure = new Error("open failed");
  let shouldFail = true;
  const harness = createHarness(
    undefined,
    {},
    {
      open: async (document, options) => {
        if (shouldFail) throw failure;
        await harness.installProjectDocument(document, options);
      },
    },
  );
  const target = hydrationTarget({
    activeDocumentId: "doc-a",
    documentIds: ["doc-a"],
    scopeKey: "a",
  });
  harness.coordinator.offerDesiredState(target);
  await waitForStatus(harness.coordinator, "failed");
  assert.equal(harness.failures.length, 1);
  harness.coordinator.offerDesiredState({ ...target });
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(harness.events.length, 1);
  shouldFail = false;
  assert.equal(harness.coordinator.retryFailedTarget(target.targetKey), true);
  assert.deepEqual(harness.coordinator.getSnapshot(), {
    status: "reconciling",
    targetKey: target.targetKey,
  });
  await waitForStatus(harness.coordinator, "hydrated");
  assert.equal(harness.failures.length, 1);
  assert.equal(
    harness.events.filter((event) => event.startsWith("open:")).length,
    2,
  );
  assert.equal(harness.coordinator.retryFailedTarget(target.targetKey), false);
});

test("an explicit retry failure reports once and remains suppressed", async () => {
  const harness = createHarness(
    undefined,
    {},
    {
      open: async () => {
        throw new Error("open failed");
      },
    },
  );
  const target = hydrationTarget({
    activeDocumentId: "doc-a",
    documentIds: ["doc-a"],
    scopeKey: "a",
  });
  harness.coordinator.offerDesiredState(target);
  await waitForStatus(harness.coordinator, "failed");

  assert.equal(harness.coordinator.retryFailedTarget(target.targetKey), true);
  await waitForStatus(harness.coordinator, "failed");
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(harness.failures.length, 2);
  assert.equal(
    harness.events.filter((event) => event.startsWith("open:")).length,
    2,
  );
  assert.equal(harness.coordinator.retryFailedTarget("obsolete-target"), false);
});

test("a stale retry cannot alter a replacement target's failure", async () => {
  const harness = createHarness(
    undefined,
    {},
    {
      open: async (document) => {
        throw new Error(`${document.id} failed`);
      },
    },
  );
  const targetA = hydrationTarget({
    activeDocumentId: "doc-a",
    documentIds: ["doc-a"],
    scopeKey: "a",
  });
  const targetB = hydrationTarget({
    activeDocumentId: "doc-b",
    documentIds: ["doc-b"],
    scopeKey: "b",
  });
  harness.coordinator.offerDesiredState(targetA);
  await waitForStatus(harness.coordinator, "failed");
  harness.coordinator.offerDesiredState(targetB);
  await waitForStatus(harness.coordinator, "failed");
  const failedB = harness.coordinator.getSnapshot();

  assert.equal(harness.coordinator.retryFailedTarget(targetA.targetKey), false);
  assert.equal(harness.coordinator.getSnapshot(), failedB);
  harness.coordinator.offerDesiredState({ ...targetB });
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(
    harness.events.filter((event) => event === "open:doc-b:none").length,
    1,
  );
  assert.equal(harness.coordinator.retryFailedTarget(targetB.targetKey), true);
  await waitForStatus(harness.coordinator, "failed");
  assert.equal(harness.failures.length, 3);
});

test("a command that throws after changing viewer truth continues", async () => {
  const commandError = new Error("late command error");
  const harness = createHarness(
    undefined,
    {},
    {
      open: async (document, options) => {
        await harness.installProjectDocument(document, options);
        throw commandError;
      },
    },
  );
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-a",
      documentIds: ["doc-a"],
      scopeKey: "a",
    }),
  );
  await waitForStatus(harness.coordinator, "hydrated");
  assert.deepEqual(harness.failures, []);
});

test("a close that throws without changing truth fails once", async () => {
  const closeError = new Error("close failed");
  const harness = createHarness(
    {
      activeDocumentId: "stale",
      openDocumentIds: ["stale"],
      documents: {
        stale: createProjectViewerDocumentSnapshot({
          id: "stale",
          name: "Stale.pdf",
          status: "loaded",
          error: null,
        }),
      },
    },
    {},
    { close: async () => Promise.reject(closeError) },
  );
  const target = hydrationTarget({
    activeDocumentId: null,
    documentIds: [],
    scopeKey: "thread",
  });
  harness.coordinator.offerDesiredState(target);
  await waitForStatus(harness.coordinator, "failed");
  harness.coordinator.offerDesiredState({ ...target });
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(
    harness.events.filter((event) => event === "close:stale").length,
    1,
  );
  assert.equal(harness.failures.length, 1);
  assert.equal(harness.failures[0]?.type, "close-failed");
});

test("a close that throws after removing the document is replanned", async () => {
  const closeError = new Error("late close error");
  const harness = createHarness(
    {
      activeDocumentId: "stale",
      openDocumentIds: ["stale"],
      documents: {
        stale: createProjectViewerDocumentSnapshot({
          id: "stale",
          name: "Stale.pdf",
          status: "loaded",
          error: null,
        }),
      },
    },
    {},
    {
      close: async (documentId) => {
        await harness.removeDocument(documentId);
        throw closeError;
      },
    },
  );
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-a",
      documentIds: ["doc-a"],
      scopeKey: "thread",
    }),
  );
  await waitForStatus(harness.coordinator, "hydrated");
  assert.deepEqual(harness.failures, []);
  assert.deepEqual(harness.getViewerState().openDocumentIds, ["doc-a"]);
});

test("activation must be confirmed before hydration is published", async () => {
  const harness = createHarness(undefined, {}, { activate: () => undefined });
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-a",
      documentIds: ["doc-a"],
      scopeKey: "thread",
    }),
  );
  await waitForStatus(harness.coordinator, "failed");
  assert.equal(harness.failures.length, 1);
  assert.equal(harness.failures[0]?.type, "activate-failed");
});

test("a materially different target is eligible after failure", async () => {
  const harness = createHarness(
    undefined,
    {},
    {
      open: async (document, options) => {
        if (document.id === "doc-a") throw new Error("A failed");
        await harness.installProjectDocument(document, options);
      },
    },
  );
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-a",
      documentIds: ["doc-a"],
      scopeKey: "a",
    }),
  );
  await waitForStatus(harness.coordinator, "failed");
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-b",
      documentIds: ["doc-b"],
      scopeKey: "b",
    }),
  );
  await waitForStatus(harness.coordinator, "hydrated");
  assert.equal(harness.getViewerState().activeDocumentId, "doc-b");
});

test("returning to a failed semantic target after leaving admits it again", async () => {
  let failTargetA = true;
  const harness = createHarness(
    undefined,
    {},
    {
      open: async (document, options) => {
        if (document.id === "doc-a" && failTargetA) {
          throw new Error("A failed");
        }
        await harness.installProjectDocument(document, options);
      },
    },
  );
  const targetA = hydrationTarget({
    activeDocumentId: "doc-a",
    documentIds: ["doc-a"],
    scopeKey: "a",
  });
  const targetB = hydrationTarget({
    activeDocumentId: "doc-b",
    documentIds: ["doc-b"],
    scopeKey: "b",
  });

  harness.coordinator.offerDesiredState(targetA);
  await waitForStatus(harness.coordinator, "failed");
  harness.coordinator.offerDesiredState(targetB);
  await waitForStatus(harness.coordinator, "hydrated");

  failTargetA = false;
  const returningTargetA = hydrationTarget({
    activeDocumentId: "doc-a",
    documentIds: ["doc-a"],
    scopeKey: "a",
  });
  assert.equal(returningTargetA.targetKey, targetA.targetKey);
  harness.coordinator.offerDesiredState(returningTargetA);
  await waitForStatus(harness.coordinator, "hydrated");

  assert.equal(harness.getViewerState().activeDocumentId, "doc-a");
  assert.equal(
    harness.events.filter((event) => event === "open:doc-a:none").length,
    2,
  );
});

test("pending retires a failed target and readmits the same semantic target once", async () => {
  let failTargetA = true;
  const harness = createHarness(
    undefined,
    {},
    {
      open: async (document, options) => {
        if (failTargetA) throw new Error("A failed");
        await harness.installProjectDocument(document, options);
      },
    },
  );
  const targetA = hydrationTarget({
    activeDocumentId: "doc-a",
    documentIds: ["doc-a"],
    scopeKey: "a",
  });

  harness.coordinator.offerDesiredState(targetA);
  await waitForStatus(harness.coordinator, "failed");
  const capturedRetry = harness.coordinator.retryFailedTarget;

  harness.coordinator.offerDesiredState({
    kind: "pending",
    hydrationScopeKey: "pending-a",
  });
  assert.equal(harness.coordinator.getSnapshot().status, "idle");
  assert.equal(capturedRetry(targetA.targetKey), false);

  failTargetA = false;
  const returningTargetA = hydrationTarget({
    activeDocumentId: "doc-a",
    documentIds: ["doc-a"],
    scopeKey: "a",
  });
  assert.equal(returningTargetA.targetKey, targetA.targetKey);
  harness.coordinator.offerDesiredState(returningTargetA);
  await waitForStatus(harness.coordinator, "hydrated");

  assert.equal(harness.getViewerState().activeDocumentId, "doc-a");
  assert.equal(
    harness.events.filter((event) => event === "open:doc-a:none").length,
    2,
  );
  assert.equal(harness.failures.length, 1);
});

test("disposal during an operation prevents later publication and reporting", async () => {
  const pendingOpen = deferred();
  const harness = createHarness(
    undefined,
    {},
    {
      open: async (document, options) => {
        await pendingOpen.promise;
        await harness.installProjectDocument(document, options);
        throw new Error("late failure");
      },
    },
  );
  const target = hydrationTarget({
    activeDocumentId: "doc-a",
    documentIds: ["doc-a"],
    scopeKey: "a",
  });
  harness.coordinator.offerDesiredState(target);
  await new Promise<void>((resolve) => setImmediate(resolve));
  harness.coordinator.dispose();
  pendingOpen.resolve();
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(harness.coordinator.getSnapshot().status, "reconciling");
  assert.deepEqual(harness.failures, []);
  assert.equal(
    harness.events.some((event) => event.startsWith("activate:")),
    false,
  );
});

test("a retry captured from a failed target is inert after disposal", async () => {
  const harness = createHarness(
    undefined,
    {},
    {
      open: async () => {
        throw new Error("open failed");
      },
    },
  );
  const target = hydrationTarget({
    activeDocumentId: "doc-a",
    documentIds: ["doc-a"],
    scopeKey: "a",
  });
  const publications: unknown[] = [];
  harness.coordinator.subscribe(() => {
    publications.push(harness.coordinator.getSnapshot());
  });

  harness.coordinator.offerDesiredState(target);
  await waitForStatus(harness.coordinator, "failed");
  const failedSnapshot = harness.coordinator.getSnapshot();
  const retry = harness.coordinator.retryFailedTarget;
  const eventCount = harness.events.length;
  const failureCount = harness.failures.length;
  publications.length = 0;

  harness.coordinator.dispose();
  assert.equal(retry(target.targetKey), false);
  await new Promise<void>((resolve) => setImmediate(resolve));

  assert.equal(harness.coordinator.getSnapshot(), failedSnapshot);
  assert.equal(harness.events.length, eventCount);
  assert.equal(harness.failures.length, failureCount);
  assert.deepEqual(publications, []);
});

test("server snapshot and each coordinator start from one stable idle object", () => {
  const first = createHarness().coordinator;
  const second = createHarness().coordinator;
  assert.equal(
    getPdfWorkspaceHydrationServerSnapshot(),
    IDLE_PDF_WORKSPACE_HYDRATION_STATUS,
  );
  assert.equal(
    getPdfWorkspaceHydrationServerSnapshot(),
    getPdfWorkspaceHydrationServerSnapshot(),
  );
  assert.equal(first.getSnapshot(), IDLE_PDF_WORKSPACE_HYDRATION_STATUS);
  assert.equal(second.getSnapshot(), IDLE_PDF_WORKSPACE_HYDRATION_STATUS);
});
