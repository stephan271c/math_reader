import assert from "node:assert/strict";
import { test } from "node:test";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import type { VisibleWorkspaceScope } from "@/lib/workspace/visible-scope";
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
  scope,
}: {
  activeDocumentId: string | null;
  documentIds: string[];
  pages?: Record<string, number>;
  scope: VisibleWorkspaceScope;
}): PdfWorkspaceHydrationTarget {
  const desiredState = derivePdfWorkspaceHydrationDesiredState({
    hasDocumentIdsQuery: false,
    persistedWorkspace: {
      activeDocumentId,
      openDocumentIds: documentIds,
      pageByDocumentId: pages,
      updatedAt: "",
    },
    projectDocuments: documentIds.map(documentFixture),
    projectDocumentsLoaded: true,
    scope,
    selectedDocumentIds: [],
  });
  assert.equal(desiredState.kind, "target");
  return desiredState as PdfWorkspaceHydrationTarget;
}

const DEFAULT_SCOPE: VisibleWorkspaceScope = {
  apiUrl: "http://api.test",
  projectId: "project-1",
  threadId: "thread",
};

type CommandOverrides = {
  activate?: (documentId: string) => void;
  open?: (
    document: ProjectDocumentSummaryRead,
    options?: OpenDocumentOptions,
    signal?: AbortSignal,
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

  const openDefault = async (
    document: ProjectDocumentSummaryRead,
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
    getViewerSnapshot: () => ({ viewerState, currentPageByDocument }),
    openDocument: async (document, options, signal) => {
      events.push(
        `open:${document.id}:${options?.initialPageNumber ?? "none"}`,
      );
      await (overrides.open?.(document, options, signal) ??
        openDefault(document, options));
    },
    openViewerDocumentIdForBackendId: (backendDocumentId) =>
      viewerState.openDocumentIds.find((viewerDocumentId) => {
        const document = viewerState.documents[viewerDocumentId];
        return (
          document?.source === "project" && document.id === backendDocumentId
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
      document: ProjectDocumentSummaryRead,
      options?: OpenDocumentOptions,
    ) => openDefault(document, options),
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
      scope: { ...DEFAULT_SCOPE, threadId: null },
    }),
  );

  await waitForStatus(harness.coordinator, "hydrated");
  assert.deepEqual(harness.events, ["open:doc-a:7", "activate:doc-a"]);
  assert.equal(harness.getPages()["doc-a"], 7);
  assert.equal(harness.getViewerState().activeDocumentId, "doc-a");
});

test("thread resume adds missing documents and restores saved focus", async () => {
  const harness = createHarness({
    activeDocumentId: "doc-1",
    openDocumentIds: ["doc-1"],
    documents: {
      "doc-1": createProjectViewerDocumentSnapshot({
        id: "doc-1",
        name: "One.pdf",
        status: "loaded",
        error: null,
      }),
    },
  });
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-3",
      documentIds: ["doc-2", "doc-3"],
      pages: { "doc-2": 6, "doc-3": 11 },
      scope: DEFAULT_SCOPE,
    }),
  );

  await waitForStatus(harness.coordinator, "hydrated");
  assert.deepEqual(harness.events, [
    "open:doc-2:6",
    "open:doc-3:11",
    "activate:doc-3",
  ]);
  assert.deepEqual(harness.getViewerState().openDocumentIds, [
    "doc-1",
    "doc-2",
    "doc-3",
  ]);
  assert.equal(harness.getViewerState().activeDocumentId, "doc-3");
  assert.equal(harness.getPages()["doc-3"], 11);
});

test("already-satisfied target ignores extra viewer documents", async () => {
  const harness = createHarness(
    {
      activeDocumentId: "doc-a",
      openDocumentIds: ["extra", "local", "doc-a"],
      documents: {
        extra: createProjectViewerDocumentSnapshot({
          id: "extra",
          name: "Extra.pdf",
          status: "loaded",
          error: null,
        }),
        local: createLocalUploadViewerDocumentSnapshot({
          viewerId: "local",
          name: "Local.pdf",
          status: "loaded",
          error: null,
        }),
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
      scope: DEFAULT_SCOPE,
    }),
  );
  await waitForStatus(harness.coordinator, "hydrated");
  assert.deepEqual(harness.events, []);
  assert.deepEqual(harness.getViewerState().openDocumentIds, [
    "extra",
    "local",
    "doc-a",
  ]);
});

test("rapid thread switching coalesces to the latest target without stale focus", async () => {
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
      scope: { ...DEFAULT_SCOPE, threadId: "a" },
    }),
  );
  await new Promise<void>((resolve) => setImmediate(resolve));
  const latest = hydrationTarget({
    activeDocumentId: "doc-c",
    documentIds: ["doc-c"],
    scope: { ...DEFAULT_SCOPE, threadId: "c" },
  });
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-b",
      documentIds: ["doc-b"],
      scope: { ...DEFAULT_SCOPE, threadId: "b" },
    }),
  );
  harness.coordinator.offerDesiredState(latest);
  pendingOpen.resolve();

  await waitForStatus(harness.coordinator, "hydrated");
  assert.deepEqual(harness.getViewerState().openDocumentIds, [
    "doc-a",
    "doc-c",
  ]);
  assert.equal(harness.getViewerState().activeDocumentId, "doc-c");
  assert.deepEqual(published, [latest.targetKey]);
  assert.equal(harness.events.includes("open:doc-b:none"), false);
});

test("scope replacement aborts an obsolete command and admits the replacement immediately", async () => {
  const obsoleteSignals: AbortSignal[] = [];
  const harness = createHarness(
    undefined,
    {},
    {
      open: async (document, options, signal) => {
        if (document.id === "doc-a") {
          assert.ok(signal);
          obsoleteSignals.push(signal);
          await new Promise<void>((_resolve, reject) => {
            signal.addEventListener(
              "abort",
              () => reject(new Error("obsolete command aborted")),
              { once: true },
            );
          });
          return;
        }
        await harness.installProjectDocument(document, options);
      },
    },
  );
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-a",
      documentIds: ["doc-a"],
      scope: { ...DEFAULT_SCOPE, threadId: "a" },
    }),
  );
  await new Promise<void>((resolve) => setImmediate(resolve));

  const replacement = hydrationTarget({
    activeDocumentId: "doc-b",
    documentIds: ["doc-b"],
    scope: { ...DEFAULT_SCOPE, threadId: "b" },
  });
  harness.coordinator.offerDesiredState(replacement);

  await waitForStatus(harness.coordinator, "hydrated");
  assert.equal(obsoleteSignals[0]?.aborted, true);
  assert.deepEqual(harness.coordinator.getSnapshot(), {
    status: "hydrated",
    targetKey: replacement.targetKey,
  });
  assert.deepEqual(harness.getViewerState().openDocumentIds, ["doc-b"]);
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
      scope: { ...DEFAULT_SCOPE, threadId: "a" },
    }),
  );
  await new Promise<void>((resolve) => setImmediate(resolve));
  const pending: PdfWorkspaceHydrationDesiredState = {
    kind: "pending",
    scope: { ...DEFAULT_SCOPE, threadId: "b" },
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

test("a project and API replacement leaves an obsolete open completion inert", async () => {
  const pendingOpen = deferred();
  const harness = createHarness(
    undefined,
    {},
    {
      open: async (document, options) => {
        if (document.id === "old-doc") {
          await pendingOpen.promise;
          return;
        }
        await harness.installProjectDocument(document, options);
      },
    },
  );
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "old-doc",
      documentIds: ["old-doc"],
      scope: {
        apiUrl: "http://old-api.test",
        projectId: "old-project",
        threadId: "old-scope",
      },
    }),
  );
  await new Promise<void>((resolve) => setImmediate(resolve));
  const replacement = hydrationTarget({
    activeDocumentId: "new-doc",
    documentIds: ["new-doc"],
    scope: {
      apiUrl: "http://new-api.test",
      projectId: "new-project",
      threadId: "new-scope",
    },
  });
  harness.coordinator.offerDesiredState(replacement);
  pendingOpen.resolve();

  await waitForStatus(harness.coordinator, "hydrated");
  assert.deepEqual(harness.getViewerState().openDocumentIds, ["new-doc"]);
  assert.equal(harness.getViewerState().activeDocumentId, "new-doc");
  assert.equal(harness.events.includes("activate:old-doc"), false);
  assert.deepEqual(harness.coordinator.getSnapshot(), {
    status: "hydrated",
    targetKey: replacement.targetKey,
  });
});

test("an empty thread target preserves viewer state and later user opens", async () => {
  const harness = createHarness({
    activeDocumentId: "existing",
    openDocumentIds: ["existing"],
    documents: {
      existing: createProjectViewerDocumentSnapshot({
        id: "existing",
        name: "Existing.pdf",
        status: "loaded",
        error: null,
      }),
    },
  });
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: null,
      documentIds: [],
      scope: { ...DEFAULT_SCOPE, threadId: "empty" },
    }),
  );
  await waitForStatus(harness.coordinator, "hydrated");
  assert.deepEqual(harness.events, []);
  assert.equal(harness.getViewerState().activeDocumentId, "existing");

  await harness.installProjectDocument(documentFixture("user-opened"));
  await new Promise<void>((resolve) => setImmediate(resolve));

  assert.deepEqual(harness.events, []);
  assert.deepEqual(harness.getViewerState().openDocumentIds, [
    "existing",
    "user-opened",
  ]);
  assert.equal(harness.getViewerState().activeDocumentId, "existing");
});

test("current unchanged failure reports once and requires explicit retry", async () => {
  const failure = new Error("open failed");
  let shouldFail = true;
  const harness = createHarness(
    {
      activeDocumentId: "existing",
      openDocumentIds: ["existing"],
      documents: {
        existing: createProjectViewerDocumentSnapshot({
          id: "existing",
          name: "Existing.pdf",
          status: "loaded",
          error: null,
        }),
      },
    },
    { existing: 2 },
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
    scope: { ...DEFAULT_SCOPE, threadId: "a" },
  });
  harness.coordinator.offerDesiredState(target);
  await waitForStatus(harness.coordinator, "failed");
  assert.equal(harness.failures.length, 1);
  assert.deepEqual(harness.getViewerState().openDocumentIds, ["existing"]);
  assert.equal(harness.getViewerState().activeDocumentId, "existing");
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
  assert.deepEqual(harness.getViewerState().openDocumentIds, [
    "existing",
    "doc-a",
  ]);
  assert.equal(harness.getViewerState().activeDocumentId, "doc-a");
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
    scope: { ...DEFAULT_SCOPE, threadId: "a" },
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
    scope: { ...DEFAULT_SCOPE, threadId: "a" },
  });
  const targetB = hydrationTarget({
    activeDocumentId: "doc-b",
    documentIds: ["doc-b"],
    scope: { ...DEFAULT_SCOPE, threadId: "b" },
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
      scope: { ...DEFAULT_SCOPE, threadId: "a" },
    }),
  );
  await waitForStatus(harness.coordinator, "hydrated");
  assert.deepEqual(harness.failures, []);
});

test("an already-open saved active document is activated before its confirmed restore", async () => {
  const harness = createHarness(
    {
      activeDocumentId: "extra",
      openDocumentIds: ["extra", "doc-a"],
      documents: {
        extra: createProjectViewerDocumentSnapshot({
          id: "extra",
          name: "Extra.pdf",
          status: "loaded",
          error: null,
        }),
        "doc-a": createProjectViewerDocumentSnapshot({
          id: "doc-a",
          name: "A.pdf",
          status: "loaded",
          error: null,
        }),
      },
    },
    { extra: 2, "doc-a": 1 },
  );
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-a",
      documentIds: ["doc-a"],
      pages: { "doc-a": 4 },
      scope: DEFAULT_SCOPE,
    }),
  );

  await waitForStatus(harness.coordinator, "hydrated");
  assert.deepEqual(harness.events, ["activate:doc-a", "open:doc-a:4"]);
  assert.equal(harness.getPages()["doc-a"], 4);
  assert.equal(harness.getViewerState().activeDocumentId, "doc-a");
  assert.deepEqual(harness.getViewerState().openDocumentIds, [
    "extra",
    "doc-a",
  ]);
});

test("an already-open non-active thread document is not rewound", async () => {
  const harness = createHarness(
    {
      activeDocumentId: "doc-active",
      openDocumentIds: ["doc-background", "doc-active"],
      documents: {
        "doc-background": createProjectViewerDocumentSnapshot({
          id: "doc-background",
          name: "Background.pdf",
          status: "loaded",
          error: null,
        }),
        "doc-active": createProjectViewerDocumentSnapshot({
          id: "doc-active",
          name: "Active.pdf",
          status: "loaded",
          error: null,
        }),
      },
    },
    { "doc-background": 1, "doc-active": 8 },
  );
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-active",
      documentIds: ["doc-background", "doc-active"],
      pages: { "doc-background": 6, "doc-active": 8 },
      scope: DEFAULT_SCOPE,
    }),
  );

  await waitForStatus(harness.coordinator, "hydrated");
  assert.deepEqual(harness.events, []);
  assert.deepEqual(harness.failures, []);
  assert.equal(harness.getPages()["doc-background"], 1);
});

test("a page command that throws after changing viewer truth continues", async () => {
  const pageError = new Error("late page error");
  const harness = createHarness(
    {
      activeDocumentId: "extra",
      openDocumentIds: ["extra", "doc-a"],
      documents: {
        extra: createProjectViewerDocumentSnapshot({
          id: "extra",
          name: "Extra.pdf",
          status: "loaded",
          error: null,
        }),
        "doc-a": createProjectViewerDocumentSnapshot({
          id: "doc-a",
          name: "A.pdf",
          status: "loaded",
          error: null,
        }),
      },
    },
    { extra: 2, "doc-a": 1 },
    {
      open: async (document, options) => {
        await harness.installProjectDocument(document, options);
        throw pageError;
      },
    },
  );
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-a",
      documentIds: ["doc-a"],
      pages: { "doc-a": 4 },
      scope: DEFAULT_SCOPE,
    }),
  );

  await waitForStatus(harness.coordinator, "hydrated");
  assert.deepEqual(harness.events, ["activate:doc-a", "open:doc-a:4"]);
  assert.deepEqual(harness.failures, []);
});

test("activation must be confirmed before hydration is published", async () => {
  const harness = createHarness(undefined, {}, { activate: () => undefined });
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-a",
      documentIds: ["doc-a"],
      scope: DEFAULT_SCOPE,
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
      scope: { ...DEFAULT_SCOPE, threadId: "a" },
    }),
  );
  await waitForStatus(harness.coordinator, "failed");
  harness.coordinator.offerDesiredState(
    hydrationTarget({
      activeDocumentId: "doc-b",
      documentIds: ["doc-b"],
      scope: { ...DEFAULT_SCOPE, threadId: "b" },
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
    scope: { ...DEFAULT_SCOPE, threadId: "a" },
  });
  const targetB = hydrationTarget({
    activeDocumentId: "doc-b",
    documentIds: ["doc-b"],
    scope: { ...DEFAULT_SCOPE, threadId: "b" },
  });

  harness.coordinator.offerDesiredState(targetA);
  await waitForStatus(harness.coordinator, "failed");
  harness.coordinator.offerDesiredState(targetB);
  await waitForStatus(harness.coordinator, "hydrated");

  failTargetA = false;
  const returningTargetA = hydrationTarget({
    activeDocumentId: "doc-a",
    documentIds: ["doc-a"],
    scope: { ...DEFAULT_SCOPE, threadId: "a" },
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
    scope: { ...DEFAULT_SCOPE, threadId: "a" },
  });

  harness.coordinator.offerDesiredState(targetA);
  await waitForStatus(harness.coordinator, "failed");
  const capturedRetry = harness.coordinator.retryFailedTarget;

  harness.coordinator.offerDesiredState({
    kind: "pending",
    scope: { ...DEFAULT_SCOPE, threadId: "pending-a" },
  });
  assert.equal(harness.coordinator.getSnapshot().status, "idle");
  assert.equal(capturedRetry(targetA.targetKey), false);

  failTargetA = false;
  const returningTargetA = hydrationTarget({
    activeDocumentId: "doc-a",
    documentIds: ["doc-a"],
    scope: { ...DEFAULT_SCOPE, threadId: "a" },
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
    scope: { ...DEFAULT_SCOPE, threadId: "a" },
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
    scope: { ...DEFAULT_SCOPE, threadId: "a" },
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
