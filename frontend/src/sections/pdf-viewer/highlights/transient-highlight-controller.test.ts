import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";

import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import { createProjectViewerDocumentSnapshot } from "@/lib/pdf/viewer-state";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { createVisibleAnnotationAdapter } from "./transient-highlight-test-utils";
import { TransientHighlightController } from "./transient-highlight-controller";
import {
  CITATION_FOCUS_HIGHLIGHT_OWNER,
  SELECTION_PREVIEW_HIGHLIGHT_OWNER,
  TRANSIENT_HIGHLIGHT_CONTENTS,
  pendingSelectionHighlightOwnerKey,
  type TransientHighlightOwnerKey,
} from "./transient-highlights";

function deferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((promiseResolve) => {
    resolve = promiseResolve;
  });
  return { promise, resolve };
}

function createController(documentIds: string[]) {
  const viewerState = {
    activeDocumentId: documentIds[0] ?? null,
    openDocumentIds: documentIds,
    documents: Object.fromEntries(
      documentIds.map((documentId) => [
        documentId,
        createProjectViewerDocumentSnapshot({
          id: documentId,
          name: `${documentId}.pdf`,
          status: "loaded" as const,
          error: null,
        }),
      ]),
    ),
  };
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter();
  const controller = new TransientHighlightController({
    annotationPort: visibleAnnotationAdapter.adapter,
    initialOpenDocumentIds: documentIds,
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });
  return { controller, visibleAnnotationAdapter };
}

function replaceOwner(
  controller: TransientHighlightController,
  documentId: string,
  regions: DrawableHighlightRegion[],
  ownerKey: TransientHighlightOwnerKey = SELECTION_PREVIEW_HIGHLIGHT_OWNER,
) {
  return controller.replaceTransientHighlightOwner(
    documentId,
    ownerKey,
    regions,
    { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
  );
}

function seed(controller: TransientHighlightController, documentId: string) {
  assert.deepEqual(
    replaceOwner(controller, documentId, [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
    ]),
    { status: "applied" },
  );
  const [ref] = controller.getTransientHighlightRefs(
    documentId,
    SELECTION_PREVIEW_HIGHLIGHT_OWNER,
  );
  assert.ok(ref);
  return ref;
}

test("pending owners remain isolated across replacement, clear, documents, and citation focus", async () => {
  const documentA = "document-a";
  const documentB = "document-b";
  const ownerA1 = pendingSelectionHighlightOwnerKey("a1");
  const ownerA2 = pendingSelectionHighlightOwnerKey("a2");
  const ownerB1 = pendingSelectionHighlightOwnerKey("b1");
  const { controller, visibleAnnotationAdapter } = createController([
    documentA,
    documentB,
  ]);

  assert.deepEqual(
    replaceOwner(
      controller,
      documentA,
      [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
      ownerA1,
    ),
    { status: "applied" },
  );
  assert.deepEqual(
    replaceOwner(
      controller,
      documentA,
      [{ page_index: 1, bbox_2d: [5, 6, 7, 8] }],
      ownerA2,
    ),
    { status: "applied" },
  );
  assert.deepEqual(
    replaceOwner(
      controller,
      documentB,
      [{ page_index: 2, bbox_2d: [9, 10, 11, 12] }],
      ownerB1,
    ),
    { status: "applied" },
  );
  const [originalA1] = controller.getTransientHighlightRefs(documentA, ownerA1);
  const [originalA2] = controller.getTransientHighlightRefs(documentA, ownerA2);
  const [originalB1] = controller.getTransientHighlightRefs(documentB, ownerB1);
  assert.ok(originalA1 && originalA2 && originalB1);

  const focusPorts = {
    adapter: {
      activateViewerDocument: () => true,
      isViewerDocumentAvailable: () => true,
      scrollToPage: () => undefined,
    },
    ensureBackendDocumentOpen: async () => undefined,
    reportFailure: () => undefined,
  };
  assert.deepEqual(
    await controller.highlightBackendDocumentRegions({
      backendDocumentId: documentA,
      focusPorts,
      regions: [{ page_index: 3, bbox_2d: [13, 14, 15, 16] }],
    }),
    { status: "applied" },
  );
  const [citationA] = controller.getTransientHighlightRefs(
    documentA,
    CITATION_FOCUS_HIGHLIGHT_OWNER,
  );
  assert.ok(citationA);

  assert.deepEqual(
    replaceOwner(
      controller,
      documentA,
      [{ page_index: 4, bbox_2d: [17, 18, 19, 20] }],
      ownerA1,
    ),
    { status: "applied" },
  );
  assert.deepEqual(controller.getTransientHighlightRefs(documentA, ownerA2), [
    originalA2,
  ]);
  assert.deepEqual(
    controller.getTransientHighlightRefs(
      documentA,
      CITATION_FOCUS_HIGHLIGHT_OWNER,
    ),
    [citationA],
  );

  assert.equal(
    controller.clearTransientHighlightOwner(
      { type: "viewer", viewerDocumentId: documentA },
      ownerA1,
    ),
    true,
  );
  assert.deepEqual(controller.getTransientHighlightRefs(documentA, ownerA2), [
    originalA2,
  ]);
  assert.deepEqual(controller.getTransientHighlightRefs(documentB, ownerB1), [
    originalB1,
  ]);
  assert.deepEqual(
    controller.getTransientHighlightRefs(
      documentA,
      CITATION_FOCUS_HIGHLIGHT_OWNER,
    ),
    [citationA],
  );

  assert.deepEqual(
    await controller.highlightBackendDocumentRegions({
      backendDocumentId: documentB,
      focusPorts,
      regions: [{ page_index: 5, bbox_2d: [21, 22, 23, 24] }],
    }),
    { status: "applied" },
  );
  assert.deepEqual(
    controller.getTransientHighlightRefs(
      documentA,
      CITATION_FOCUS_HIGHLIGHT_OWNER,
    ),
    [],
  );
  assert.deepEqual(controller.getTransientHighlightRefs(documentA, ownerA2), [
    originalA2,
  ]);
  assert.deepEqual(controller.getTransientHighlightRefs(documentB, ownerB1), [
    originalB1,
  ]);

  assert.equal(
    controller.clearDocumentHighlights({
      type: "viewer",
      viewerDocumentId: documentA,
    }),
    true,
  );
  assert.deepEqual(controller.getTransientHighlightRefs(documentA), []);
  assert.equal(visibleAnnotationAdapter.visibleRefsFor(documentB).length, 2);
});

test("failed owner rollback inventory remains local to that owner", () => {
  const documentId = "document-a";
  const ownerA1 = pendingSelectionHighlightOwnerKey("a1");
  const ownerA2 = pendingSelectionHighlightOwnerKey("a2");
  let failA1Create = false;
  let rejectRollback = false;
  let createAttempt = 0;
  const purgeAttempts: string[] = [];
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter({
    createAnnotation: () => {
      if (!failA1Create) return true;
      createAttempt += 1;
      return createAttempt === 1;
    },
    purgeAnnotation: (_documentId, _pageIndex, annotationId) => {
      purgeAttempts.push(annotationId);
      return !rejectRollback;
    },
  });
  const viewerState = {
    activeDocumentId: documentId,
    openDocumentIds: [documentId],
    documents: {
      [documentId]: createProjectViewerDocumentSnapshot({
        id: documentId,
        name: "Document.pdf",
        status: "loaded" as const,
        error: null,
      }),
    },
  };
  const controller = new TransientHighlightController({
    annotationPort: visibleAnnotationAdapter.adapter,
    initialOpenDocumentIds: [documentId],
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });
  assert.equal(
    replaceOwner(
      controller,
      documentId,
      [{ page_index: 4, bbox_2d: [1, 2, 3, 4] }],
      ownerA2,
    ).status,
    "applied",
  );
  assert.equal(
    replaceOwner(
      controller,
      documentId,
      [{ page_index: 5, bbox_2d: [5, 6, 7, 8] }],
      CITATION_FOCUS_HIGHLIGHT_OWNER,
    ).status,
    "applied",
  );
  const ownerA2Refs = controller.getTransientHighlightRefs(documentId, ownerA2);
  const citationRefs = controller.getTransientHighlightRefs(
    documentId,
    CITATION_FOCUS_HIGHLIGHT_OWNER,
  );

  failA1Create = true;
  rejectRollback = true;
  const outcome = replaceOwner(
    controller,
    documentId,
    [
      { page_index: 0, bbox_2d: [9, 10, 11, 12] },
      { page_index: 1, bbox_2d: [13, 14, 15, 16] },
    ],
    ownerA1,
  );
  assert.equal(outcome.status, "failed");
  const ownerA1Debt = controller.getTransientHighlightRefs(documentId, ownerA1);
  assert.equal(ownerA1Debt.length, 1);
  assert.deepEqual(
    controller.getTransientHighlightRefs(documentId, ownerA2),
    ownerA2Refs,
  );
  assert.deepEqual(
    controller.getTransientHighlightRefs(
      documentId,
      CITATION_FOCUS_HIGHLIGHT_OWNER,
    ),
    citationRefs,
  );

  purgeAttempts.length = 0;
  rejectRollback = false;
  assert.equal(
    controller.clearTransientHighlightOwner(
      { type: "viewer", viewerDocumentId: documentId },
      ownerA1,
    ),
    true,
  );
  assert.deepEqual(purgeAttempts, [ownerA1Debt[0]?.id]);
  assert.deepEqual(
    controller.getTransientHighlightRefs(documentId, ownerA2),
    ownerA2Refs,
  );
  assert.deepEqual(
    controller.getTransientHighlightRefs(
      documentId,
      CITATION_FOCUS_HIGHLIGHT_OWNER,
    ),
    citationRefs,
  );
});

test("owner clear contains and logs an adapter exception with local context", (t) => {
  const documentId = "document-a";
  const ownerKey = pendingSelectionHighlightOwnerKey("a1");
  const failure = new Error("annotation removal failed");
  const errorLogs: unknown[][] = [];
  t.mock.method(console, "error", (...args: unknown[]) => {
    errorLogs.push(args);
  });
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter({
    purgeAnnotation: () => {
      throw failure;
    },
  });
  const viewerState = {
    activeDocumentId: documentId,
    openDocumentIds: [documentId],
    documents: {
      [documentId]: createProjectViewerDocumentSnapshot({
        id: documentId,
        name: "Document.pdf",
        status: "loaded" as const,
        error: null,
      }),
    },
  };
  const controller = new TransientHighlightController({
    annotationPort: visibleAnnotationAdapter.adapter,
    initialOpenDocumentIds: [documentId],
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });
  assert.equal(
    replaceOwner(
      controller,
      documentId,
      [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
      ownerKey,
    ).status,
    "applied",
  );
  const refs = controller.getTransientHighlightRefs(documentId, ownerKey);

  assert.equal(
    controller.clearTransientHighlightOwner(
      { type: "viewer", viewerDocumentId: documentId },
      ownerKey,
    ),
    false,
  );

  assert.deepEqual(
    controller.getTransientHighlightRefs(documentId, ownerKey),
    refs,
  );
  assert.equal(errorLogs.length, 1);
  assert.equal(
    errorLogs[0]?.[0],
    `Failed to clear transient highlight owner ${ownerKey} for ${JSON.stringify({ type: "viewer", viewerDocumentId: documentId })}`,
  );
  assert.deepEqual(errorLogs[0]?.[1], {
    error_message: failure.message,
    error_name: failure.name,
    stack: failure.stack,
  });
});

test("suspension restores unchanged owners without resurrecting cleared or replaced owners", async () => {
  const documentId = "document-a";
  const ownerA1 = pendingSelectionHighlightOwnerKey("a1");
  const ownerA2 = pendingSelectionHighlightOwnerKey("a2");
  const { controller, visibleAnnotationAdapter } = createController([
    documentId,
  ]);
  for (const [ownerKey, pageIndex] of [
    [ownerA1, 0],
    [ownerA2, 1],
    [CITATION_FOCUS_HIGHLIGHT_OWNER, 2],
  ] as const) {
    assert.equal(
      replaceOwner(
        controller,
        documentId,
        [{ page_index: pageIndex, bbox_2d: [1, 2, 3, 4] }],
        ownerKey,
      ).status,
      "applied",
    );
  }
  const citationRefs = controller.getTransientHighlightRefs(
    documentId,
    CITATION_FOCUS_HIGHLIGHT_OWNER,
  );
  const entered = deferred<void>();
  const release = deferred<void>();
  const suspension = controller.withTransientHighlightsSuspended({
    isCurrent: () => true,
    run: async () => {
      assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), []);
      entered.resolve();
      await release.promise;
    },
    viewerDocumentId: documentId,
  });
  await entered.promise;

  assert.equal(
    controller.clearTransientHighlightOwner(
      { type: "viewer", viewerDocumentId: documentId },
      ownerA1,
    ),
    true,
  );
  assert.equal(
    replaceOwner(
      controller,
      documentId,
      [{ page_index: 9, bbox_2d: [9, 10, 11, 12] }],
      ownerA2,
    ).status,
    "applied",
  );
  const replacementA2 = controller.getTransientHighlightRefs(
    documentId,
    ownerA2,
  );
  release.resolve();
  await suspension;

  assert.deepEqual(
    controller.getTransientHighlightRefs(documentId, ownerA1),
    [],
  );
  assert.deepEqual(
    controller.getTransientHighlightRefs(documentId, ownerA2),
    replacementA2,
  );
  assert.deepEqual(
    controller.getTransientHighlightRefs(
      documentId,
      CITATION_FOCUS_HIGHLIGHT_OWNER,
    ),
    citationRefs,
  );
});

test("document close attempts each owner once and releases its bookkeeping", () => {
  const documentId = "document-a";
  const ownerA1 = pendingSelectionHighlightOwnerKey("a1");
  const ownerA2 = pendingSelectionHighlightOwnerKey("a2");
  const purgeAttempts: string[] = [];
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter({
    purgeAnnotation: (_targetDocumentId, _pageIndex, annotationId) => {
      purgeAttempts.push(annotationId);
      return false;
    },
  });
  const viewerState = {
    activeDocumentId: documentId,
    openDocumentIds: [documentId],
    documents: {
      [documentId]: createProjectViewerDocumentSnapshot({
        id: documentId,
        name: "Document.pdf",
        status: "loaded" as const,
        error: null,
      }),
    },
  };
  const controller = new TransientHighlightController({
    annotationPort: visibleAnnotationAdapter.adapter,
    initialOpenDocumentIds: [documentId],
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });
  for (const [ownerKey, pageIndex] of [
    [ownerA1, 0],
    [ownerA2, 1],
  ] as const) {
    assert.equal(
      replaceOwner(
        controller,
        documentId,
        [{ page_index: pageIndex, bbox_2d: [1, 2, 3, 4] }],
        ownerKey,
      ).status,
      "applied",
    );
  }
  const ownerA1Refs = controller.getTransientHighlightRefs(documentId, ownerA1);
  const ownerA2Refs = controller.getTransientHighlightRefs(documentId, ownerA2);

  controller.reconcileOpenDocuments([]);
  assert.deepEqual(
    [...purgeAttempts].sort(),
    [...ownerA1Refs, ...ownerA2Refs].map((ref) => ref.id).sort(),
  );
  assert.deepEqual(controller.getTransientHighlightRefs(documentId), []);
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), [
    ...ownerA1Refs,
    ...ownerA2Refs,
  ]);

  controller.dispose();
  assert.equal(purgeAttempts.length, 2);
});

test("adapter replacement attempts old refs once and releases its bookkeeping", () => {
  const documentId = "document-a";
  const ownerKey = pendingSelectionHighlightOwnerKey("a1");
  let oldAdapterPurgeAttempts = 0;
  let newAdapterPurgeAttempts = 0;
  const oldVisibleAdapter = createVisibleAnnotationAdapter({
    purgeAnnotation: () => {
      oldAdapterPurgeAttempts += 1;
      return false;
    },
  });
  const newVisibleAdapter = createVisibleAnnotationAdapter({
    purgeAnnotation: () => {
      newAdapterPurgeAttempts += 1;
      return true;
    },
  });
  const viewerState = {
    activeDocumentId: documentId,
    openDocumentIds: [documentId],
    documents: {
      [documentId]: createProjectViewerDocumentSnapshot({
        id: documentId,
        name: "Document.pdf",
        status: "loaded" as const,
        error: null,
      }),
    },
  };
  const viewerIdentity = createViewerIdentityTestResolver({
    getViewerState: () => viewerState,
  });
  const controller = new TransientHighlightController({
    annotationPort: oldVisibleAdapter.adapter,
    initialOpenDocumentIds: [documentId],
    viewerIdentity,
  });
  assert.equal(
    replaceOwner(
      controller,
      documentId,
      [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
      ownerKey,
    ).status,
    "applied",
  );
  const oldRefs = controller.getTransientHighlightRefs(documentId, ownerKey);

  controller.updatePorts({
    annotationPort: newVisibleAdapter.adapter,
    viewerIdentity,
  });
  assert.equal(oldAdapterPurgeAttempts, 1);
  assert.deepEqual(
    controller.getTransientHighlightRefs(documentId, ownerKey),
    [],
  );
  assert.deepEqual(oldVisibleAdapter.visibleRefsFor(documentId), oldRefs);

  assert.equal(
    controller.clearTransientHighlightOwner(
      { type: "viewer", viewerDocumentId: documentId },
      ownerKey,
    ),
    true,
  );
  assert.equal(newAdapterPurgeAttempts, 0);
  assert.equal(oldAdapterPurgeAttempts, 1);
  assert.deepEqual(oldVisibleAdapter.visibleRefsFor(documentId), oldRefs);
  assert.deepEqual(newVisibleAdapter.visibleRefsFor(documentId), []);
});

test("viewer identity replacement settles every current owner", () => {
  const documentId = "document-a";
  const ownerA1 = pendingSelectionHighlightOwnerKey("a1");
  const ownerA2 = pendingSelectionHighlightOwnerKey("a2");
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter();
  const viewerState = {
    activeDocumentId: documentId,
    openDocumentIds: [documentId],
    documents: {
      [documentId]: createProjectViewerDocumentSnapshot({
        id: documentId,
        name: "Document.pdf",
        status: "loaded" as const,
        error: null,
      }),
    },
  };
  const controller = new TransientHighlightController({
    annotationPort: visibleAnnotationAdapter.adapter,
    initialOpenDocumentIds: [documentId],
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });
  for (const [ownerKey, pageIndex] of [
    [ownerA1, 0],
    [ownerA2, 1],
  ] as const) {
    assert.equal(
      replaceOwner(
        controller,
        documentId,
        [{ page_index: pageIndex, bbox_2d: [1, 2, 3, 4] }],
        ownerKey,
      ).status,
      "applied",
    );
  }
  assert.equal(visibleAnnotationAdapter.visibleRefsFor(documentId).length, 2);

  controller.updatePorts({
    annotationPort: visibleAnnotationAdapter.adapter,
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });

  assert.deepEqual(controller.getTransientHighlightRefs(documentId), []);
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), []);
});

test("clear during suspension prevents restoration of the captured set", async () => {
  const documentId = "document-a";
  const { controller, visibleAnnotationAdapter } = createController([
    documentId,
  ]);
  seed(controller, documentId);
  const entered = deferred<void>();
  const release = deferred<void>();
  const suspension = controller.withTransientHighlightsSuspended({
    isCurrent: () => true,
    run: async () => {
      entered.resolve();
      await release.promise;
    },
    viewerDocumentId: documentId,
  });
  await entered.promise;

  assert.equal(controller.clearDocumentHighlights({ type: "all" }), true);
  release.resolve();
  await suspension;

  assert.deepEqual(controller.getTransientHighlightRefs(documentId), []);
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), []);
});

test("replacement during suspension survives the older finally block", async () => {
  const documentId = "document-a";
  const { controller, visibleAnnotationAdapter } = createController([
    documentId,
  ]);
  const originalRef = seed(controller, documentId);
  const entered = deferred<void>();
  const release = deferred<void>();
  const suspension = controller.withTransientHighlightsSuspended({
    isCurrent: () => true,
    run: async () => {
      entered.resolve();
      await release.promise;
    },
    viewerDocumentId: documentId,
  });
  await entered.promise;

  assert.deepEqual(
    replaceOwner(controller, documentId, [
      { page_index: 2, bbox_2d: [10, 20, 30, 40] },
    ]),
    { status: "applied" },
  );
  const [replacementRef] = controller.getTransientHighlightRefs(documentId);
  assert.ok(replacementRef);
  assert.notEqual(replacementRef.id, originalRef.id);
  release.resolve();
  await suspension;

  assert.deepEqual(controller.getTransientHighlightRefs(documentId), [
    replacementRef,
  ]);
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), [
    replacementRef,
  ]);
});

test("same-document suspensions serialize even when inventory is empty", async () => {
  const documentId = "document-a";
  const { controller } = createController([documentId]);
  const firstEntered = deferred<void>();
  const releaseFirst = deferred<void>();
  const events: string[] = [];
  const first = controller.withTransientHighlightsSuspended({
    isCurrent: () => true,
    run: async () => {
      events.push("first:start");
      firstEntered.resolve();
      await releaseFirst.promise;
      events.push("first:end");
    },
    viewerDocumentId: documentId,
  });
  await firstEntered.promise;
  const second = controller.withTransientHighlightsSuspended({
    isCurrent: () => true,
    run: async () => {
      events.push("second");
    },
    viewerDocumentId: documentId,
  });
  await Promise.resolve();
  assert.deepEqual(events, ["first:start"]);

  releaseFirst.resolve();
  await Promise.all([first, second]);
  assert.deepEqual(events, ["first:start", "first:end", "second"]);
});

test("a queued suspension captures state only after the earlier restore", async () => {
  const documentId = "document-a";
  const { controller } = createController([documentId]);
  const originalRef = seed(controller, documentId);
  const firstEntered = deferred<void>();
  const releaseFirst = deferred<void>();
  let secondObservedSuspendedState = false;
  const first = controller.withTransientHighlightsSuspended({
    isCurrent: () => true,
    run: async () => {
      firstEntered.resolve();
      await releaseFirst.promise;
    },
    viewerDocumentId: documentId,
  });
  await firstEntered.promise;
  const second = controller.withTransientHighlightsSuspended({
    isCurrent: () => true,
    run: async () => {
      secondObservedSuspendedState =
        controller.getTransientHighlightRefs(documentId).length === 0;
    },
    viewerDocumentId: documentId,
  });
  releaseFirst.resolve();
  await Promise.all([first, second]);

  assert.equal(secondObservedSuspendedState, true);
  assert.deepEqual(controller.getTransientHighlightRefs(documentId), [
    originalRef,
  ]);
});

test("queued stale suspension settles without running its body", async () => {
  const documentId = "document-a";
  const { controller } = createController([documentId]);
  const firstEntered = deferred<void>();
  const releaseFirst = deferred<void>();
  let secondCurrent = true;
  let secondRan = false;
  const first = controller.withTransientHighlightsSuspended({
    isCurrent: () => true,
    run: async () => {
      firstEntered.resolve();
      await releaseFirst.promise;
    },
    viewerDocumentId: documentId,
  });
  await firstEntered.promise;
  const second = controller.withTransientHighlightsSuspended({
    isCurrent: () => secondCurrent,
    run: async () => {
      secondRan = true;
      return "unexpected";
    },
    viewerDocumentId: documentId,
  });
  secondCurrent = false;
  releaseFirst.resolve();

  await first;
  assert.equal(await second, undefined);
  assert.equal(secondRan, false);
});

test("a rejected suspension does not poison the same-document queue", async () => {
  const documentId = "document-a";
  const { controller } = createController([documentId]);
  const firstEntered = deferred<void>();
  const releaseFirst = deferred<void>();
  const firstError = new Error("export failed");
  const first = controller.withTransientHighlightsSuspended({
    isCurrent: () => true,
    run: async () => {
      firstEntered.resolve();
      await releaseFirst.promise;
      throw firstError;
    },
    viewerDocumentId: documentId,
  });
  await firstEntered.promise;
  let secondRan = false;
  const second = controller.withTransientHighlightsSuspended({
    isCurrent: () => true,
    run: async () => {
      secondRan = true;
      return "saved";
    },
    viewerDocumentId: documentId,
  });
  releaseFirst.resolve();

  await assert.rejects(first, (error) => error === firstError);
  assert.equal(await second, "saved");
  assert.equal(secondRan, true);
});

test("partial suspension purge rolls back only successfully removed refs", async () => {
  const documentId = "document-a";
  let refusePageOne = false;
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter({
    purgeAnnotation: (_viewerDocumentId, pageIndex) =>
      !refusePageOne || pageIndex !== 1,
  });
  const viewerState = {
    activeDocumentId: documentId,
    openDocumentIds: [documentId],
    documents: {
      [documentId]: createProjectViewerDocumentSnapshot({
        id: documentId,
        name: "Document.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
  const controller = new TransientHighlightController({
    annotationPort: visibleAnnotationAdapter.adapter,
    initialOpenDocumentIds: [documentId],
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });
  assert.deepEqual(
    replaceOwner(controller, documentId, [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
      { page_index: 1, bbox_2d: [5, 6, 7, 8] },
    ]),
    { status: "applied" },
  );
  const originalRefs = controller.getTransientHighlightRefs(documentId);
  refusePageOne = true;
  let runCalled = false;

  await assert.rejects(
    controller.withTransientHighlightsSuspended({
      isCurrent: () => true,
      run: async () => {
        runCalled = true;
      },
      viewerDocumentId: documentId,
    }),
    /PDF annotations are still initializing/,
  );

  assert.equal(runCalled, false);
  assert.deepEqual(
    controller.getTransientHighlightRefs(documentId),
    originalRefs,
  );
  assert.deepEqual(
    visibleAnnotationAdapter
      .visibleRefsFor(documentId)
      .toSorted((left, right) => left.id.localeCompare(right.id)),
    originalRefs.toSorted((left, right) => left.id.localeCompare(right.id)),
  );
});

test("mixed purge outcomes keep ordered failures and filter applied refs once", (t) => {
  const documentId = "document-a";
  const firstError = new Error("page two purge failed");
  const laterError = new Error("page three purge failed");
  let phase: "mixed" | "rejection-only" | "success" = "mixed";
  const purgeAttempts: number[] = [];
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter({
    purgeAnnotation: (_viewerDocumentId, pageIndex) => {
      purgeAttempts.push(pageIndex);
      if (phase === "success") return true;
      if (pageIndex === 1) return false;
      if (phase === "mixed" && pageIndex === 2) throw firstError;
      if (phase === "mixed" && pageIndex === 3) throw laterError;
      return true;
    },
  });
  const viewerState = {
    activeDocumentId: documentId,
    openDocumentIds: [documentId],
    documents: {
      [documentId]: createProjectViewerDocumentSnapshot({
        id: documentId,
        name: "Document.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
  const controller = new TransientHighlightController({
    annotationPort: visibleAnnotationAdapter.adapter,
    initialOpenDocumentIds: [documentId],
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });
  assert.deepEqual(
    replaceOwner(
      controller,
      documentId,
      [0, 1, 2, 3, 4].map((pageIndex) => ({
        page_index: pageIndex,
        bbox_2d: [pageIndex, 2, pageIndex + 1, 4],
      })),
    ),
    { status: "applied" },
  );

  const originalFilter = Array.prototype.filter;
  let appliedRefFilterCalls = 0;
  t.after(() => {
    Array.prototype.filter = originalFilter;
  });
  Array.prototype.filter = function filter<T>(
    this: T[],
    predicate: (value: T, index: number, array: T[]) => unknown,
    thisArg?: unknown,
  ): T[] {
    if (
      this.length > 0 &&
      this.every(
        (value) =>
          typeof value === "object" &&
          value !== null &&
          "id" in value &&
          "pageIndex" in value,
      )
    ) {
      appliedRefFilterCalls += 1;
    }
    return originalFilter.call(this, predicate, thisArg);
  } as typeof Array.prototype.filter;

  assert.throws(
    () =>
      controller.clearDocumentHighlights({
        type: "viewer",
        viewerDocumentId: documentId,
      }),
    (error) => error === firstError,
  );
  assert.deepEqual(purgeAttempts, [0, 1, 2, 3, 4]);
  assert.deepEqual(
    controller
      .getTransientHighlightRefs(documentId)
      .map((ref) => ref.pageIndex),
    [1, 2, 3],
  );
  assert.equal(appliedRefFilterCalls, 1);

  phase = "rejection-only";
  purgeAttempts.length = 0;
  assert.equal(
    controller.clearDocumentHighlights({
      type: "viewer",
      viewerDocumentId: documentId,
    }),
    false,
  );
  assert.deepEqual(purgeAttempts, [1, 2, 3]);
  assert.deepEqual(
    controller
      .getTransientHighlightRefs(documentId)
      .map((ref) => ref.pageIndex),
    [1],
  );

  phase = "success";
  assert.equal(
    controller.clearDocumentHighlights({
      type: "viewer",
      viewerDocumentId: documentId,
    }),
    true,
  );
  assert.deepEqual(controller.getTransientHighlightRefs(documentId), []);
});

test("suspensions for different documents proceed independently", async () => {
  const { controller } = createController(["document-a", "document-b"]);
  seed(controller, "document-a");
  seed(controller, "document-b");
  const release = deferred<void>();
  const entered = new Set<string>();
  const bothEntered = deferred<void>();
  const suspend = (documentId: string) =>
    controller.withTransientHighlightsSuspended({
      isCurrent: () => true,
      run: async () => {
        entered.add(documentId);
        if (entered.size === 2) bothEntered.resolve();
        await release.promise;
      },
      viewerDocumentId: documentId,
    });

  const first = suspend("document-a");
  const second = suspend("document-b");
  await bothEntered.promise;
  assert.deepEqual([...entered].sort(), ["document-a", "document-b"]);
  release.resolve();
  await Promise.all([first, second]);
});

test("document close and disposal both prevent a pending restore", async () => {
  for (const action of ["close", "dispose"] as const) {
    const documentId = `document-${action}`;
    const { controller, visibleAnnotationAdapter } = createController([
      documentId,
    ]);
    seed(controller, documentId);
    const entered = deferred<void>();
    const release = deferred<void>();
    const suspension = controller.withTransientHighlightsSuspended({
      isCurrent: () => true,
      run: async () => {
        entered.resolve();
        await release.promise;
      },
      viewerDocumentId: documentId,
    });
    await entered.promise;
    if (action === "close") controller.reconcileOpenDocuments([]);
    else controller.dispose();
    release.resolve();
    await suspension;

    assert.deepEqual(controller.getTransientHighlightRefs(documentId), []);
    assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), []);
  }
});

test("a state created during the open reconciliation gap can suspend and later closes", async () => {
  const documentId = "document-a";
  const { controller, visibleAnnotationAdapter } = createController([]);
  const originalRef = seed(controller, documentId);

  controller.reconcileOpenDocuments([documentId]);
  let exportObservedEmpty = false;
  await controller.withTransientHighlightsSuspended({
    isCurrent: () => true,
    run: async () => {
      exportObservedEmpty =
        visibleAnnotationAdapter.visibleRefsFor(documentId).length === 0;
    },
    viewerDocumentId: documentId,
  });

  assert.equal(exportObservedEmpty, true);
  assert.deepEqual(controller.getTransientHighlightRefs(documentId), [
    originalRef,
  ]);
  controller.reconcileOpenDocuments([]);
  assert.deepEqual(controller.getTransientHighlightRefs(documentId), []);
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), []);
});

test("a suspension requested against the pre-open generation stays stale", async () => {
  const documentId = "document-a";
  const { controller } = createController([]);
  seed(controller, documentId);
  let ran = false;

  const suspension = controller.withTransientHighlightsSuspended({
    isCurrent: () => true,
    run: async () => {
      ran = true;
    },
    viewerDocumentId: documentId,
  });
  controller.reconcileOpenDocuments([documentId]);

  assert.equal(await suspension, undefined);
  assert.equal(ran, false);
});

test("disposal attempts cleanup once and makes subsequent controller work inert", async () => {
  const documentId = "document-a";
  let createAttempts = 0;
  let purgeAttempts = 0;
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter({
    createAnnotation: () => {
      createAttempts += 1;
      return true;
    },
    purgeAnnotation: () => {
      purgeAttempts += 1;
      return false;
    },
  });
  const viewerState = {
    activeDocumentId: documentId,
    openDocumentIds: [documentId],
    documents: {
      [documentId]: createProjectViewerDocumentSnapshot({
        id: documentId,
        name: "Document.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
  const controller = new TransientHighlightController({
    annotationPort: visibleAnnotationAdapter.adapter,
    initialOpenDocumentIds: [documentId],
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });
  const ref = seed(controller, documentId);

  controller.dispose();

  assert.equal(createAttempts, 1);
  assert.equal(purgeAttempts, 1);
  assert.deepEqual(controller.getTransientHighlightRefs(documentId), []);
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), [ref]);
  assert.deepEqual(
    controller.replaceTransientHighlightOwner(
      documentId,
      SELECTION_PREVIEW_HIGHLIGHT_OWNER,
      [{ page_index: 1, bbox_2d: [5, 6, 7, 8] }],
      { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
    ),
    { status: "failed" },
  );
  assert.equal(
    controller.clearTransientHighlightOwner(
      { type: "viewer", viewerDocumentId: documentId },
      SELECTION_PREVIEW_HIGHLIGHT_OWNER,
    ),
    false,
  );
  let ran = false;
  assert.equal(
    await controller.withTransientHighlightsSuspended({
      isCurrent: () => true,
      run: async () => {
        ran = true;
      },
      viewerDocumentId: documentId,
    }),
    undefined,
  );
  assert.equal(ran, false);

  const focusEvents: string[] = [];
  assert.deepEqual(
    await controller.highlightBackendDocumentRegions({
      backendDocumentId: documentId,
      focusPorts: {
        adapter: {
          activateViewerDocument: () => {
            focusEvents.push("activate");
            return true;
          },
          isViewerDocumentAvailable: () => true,
          scrollToPage: () => focusEvents.push("scroll"),
        },
        ensureBackendDocumentOpen: async () => undefined,
        reportFailure: () => focusEvents.push("failure"),
      },
      regions: [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
    }),
    { status: "stale" },
  );
  assert.deepEqual(focusEvents, []);
  assert.equal(createAttempts, 1);
  assert.equal(purgeAttempts, 1);
});
