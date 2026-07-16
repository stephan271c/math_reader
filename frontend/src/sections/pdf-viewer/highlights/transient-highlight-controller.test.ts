import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";

import { createProjectViewerDocumentSnapshot } from "@/lib/pdf/viewer-state";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { createVisibleAnnotationAdapter } from "./transient-highlight-test-utils";
import { TransientHighlightController } from "./transient-highlight-controller";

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

function seed(controller: TransientHighlightController, documentId: string) {
  assert.equal(
    controller.highlightOpenDocumentRegions(documentId, [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
    ]),
    true,
  );
  const [ref] = controller.getTransientHighlightRefs(documentId);
  assert.ok(ref);
  return ref;
}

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

  assert.equal(
    controller.highlightOpenDocumentRegions(documentId, [
      { page_index: 2, bbox_2d: [10, 20, 30, 40] },
    ]),
    true,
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
  assert.equal(
    controller.highlightOpenDocumentRegions(documentId, [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
      { page_index: 1, bbox_2d: [5, 6, 7, 8] },
    ]),
    true,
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
  assert.equal(
    controller.highlightOpenDocumentRegions(
      documentId,
      [0, 1, 2, 3, 4].map((pageIndex) => ({
        page_index: pageIndex,
        bbox_2d: [pageIndex, 2, pageIndex + 1, 4],
      })),
    ),
    true,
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

test("close retains partial cleanup knowledge while disposal finally forgets it", () => {
  const documentId = "document-a";
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter({
    purgeAnnotation: () => false,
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

  controller.reconcileOpenDocuments([]);
  assert.deepEqual(controller.getTransientHighlightRefs(documentId), [ref]);
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), [ref]);

  controller.dispose();
  assert.deepEqual(controller.getTransientHighlightRefs(documentId), []);
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), [ref]);
});

test("reused viewer ID does not restore closed-generation cleanup debt", async () => {
  const documentId = "document-a";
  let rejectPurge = false;
  const visibleAnnotationAdapter = createVisibleAnnotationAdapter({
    purgeAnnotation: () => !rejectPurge,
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
  const closedGenerationRef = seed(controller, documentId);

  rejectPurge = true;
  controller.reconcileOpenDocuments([]);
  assert.deepEqual(controller.getTransientHighlightRefs(documentId), [
    closedGenerationRef,
  ]);

  controller.reconcileOpenDocuments([documentId]);
  assert.equal(
    controller.highlightOpenDocumentRegions(documentId, [
      { page_index: 1, bbox_2d: [5, 6, 7, 8] },
    ]),
    true,
  );
  const newGenerationRef = visibleAnnotationAdapter
    .visibleRefsFor(documentId)
    .find((ref) => ref.id !== closedGenerationRef.id);
  assert.ok(newGenerationRef);

  rejectPurge = false;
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
    newGenerationRef,
  ]);
  assert.deepEqual(visibleAnnotationAdapter.visibleRefsFor(documentId), [
    newGenerationRef,
  ]);
});
