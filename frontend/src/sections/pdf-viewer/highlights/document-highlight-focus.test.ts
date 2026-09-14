import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { renderHook } from "@testing-library/react";
import { toast, type ToastT } from "sonner";

import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import {
  applyViewerActiveDocument,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import { PdfAdapterUserVisibleError } from "@/sections/pdf-viewer/adapter/pdf-adapter-errors";
import type {
  CitationHighlightAdapterPort,
  TransientAnnotationAdapterPort,
} from "@/sections/pdf-viewer/adapter/types";
import {
  createDeferred,
  createViewerIdentityTestResolver,
} from "@/sections/pdf-viewer/test-utils";
import { ensureBackendDocumentOpen as ensureProjectDocumentOpen } from "./ensure-backend-document-open";
import { documentFixture } from "@/sections/pdf-viewer/test-utils";
import { TransientHighlightController } from "./transient-highlight-controller";
import {
  CITATION_FOCUS_HIGHLIGHT_OWNER,
  TRANSIENT_HIGHLIGHT_CONTENTS,
  pendingSelectionHighlightOwnerKey,
} from "./transient-highlights";
import { useDocumentHighlightActions } from "./use-document-highlight-actions";

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

function openViewerState(...documentIds: string[]): ViewerState {
  return {
    activeDocumentId: documentIds[0] ?? null,
    openDocumentIds: documentIds,
    documents: Object.fromEntries(
      documentIds.map((documentId) => [
        documentId,
        createProjectViewerDocumentSnapshot({
          id: documentId,
          name: `${documentId}.pdf`,
          status: "loaded",
          error: null,
        }),
      ]),
    ),
  };
}

function renderActions({
  adapter,
  annotationPort,
  ensureBackendDocumentOpen,
  getViewerState,
}: {
  adapter: CitationHighlightAdapterPort;
  annotationPort?: TransientAnnotationAdapterPort;
  ensureBackendDocumentOpen: (backendDocumentId: string) => Promise<void>;
  getViewerState: () => ViewerState;
}) {
  const viewerIdentity = createViewerIdentityTestResolver({ getViewerState });
  const controller = new TransientHighlightController({
    annotationPort: annotationPort ?? {
      createAnnotation: () => true,
      purgeAnnotation: () => true,
    },
    initialOpenDocumentIds: getViewerState().openDocumentIds,
    viewerIdentity,
  });
  const hook = renderHook(() =>
    useDocumentHighlightActions({
      adapter,
      controller,
      ensureBackendDocumentOpen,
    }),
  );
  return { controller, controls: hook.result.current };
}

test("citation highlighting stops after explicit backend open failure", async () => {
  const toastCount = toast.getToasts().length;
  const events: string[] = [];
  const viewerState = openViewerState();
  const { controls } = renderActions({
    adapter: {
      activateViewerDocument: () => {
        events.push("activate");
        return true;
      },
      isViewerDocumentAvailable: () => true,
      scrollToPage: () => events.push("scroll"),
    },
    annotationPort: {
      createAnnotation: () => {
        events.push("create");
        return true;
      },
      purgeAnnotation: () => true,
    },
    ensureBackendDocumentOpen: async () => {
      throw new PdfAdapterUserVisibleError("Failed to open PDF", "Unavailable");
    },
    getViewerState: () => viewerState,
  });

  assert.equal(
    await controls.highlightBackendDocumentRegions("backend-doc", [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
    ]),
    false,
  );
  assert.deepEqual(events, []);
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(lastToast().title, "Failed to open PDF");
  assert.equal(lastToast().description, "Unavailable");
});

test("citation highlighting returns false when viewer activation is refused", async () => {
  const toastCount = toast.getToasts().length;
  const documentId = "backend-doc";
  const viewerState = openViewerState(documentId);
  const events: string[] = [];
  const { controls } = renderActions({
    adapter: {
      activateViewerDocument: () => {
        events.push("activate");
        return false;
      },
      isViewerDocumentAvailable: () => true,
      scrollToPage: () => events.push("scroll"),
    },
    annotationPort: {
      createAnnotation: () => {
        events.push("create");
        return true;
      },
      purgeAnnotation: () => true,
    },
    ensureBackendDocumentOpen: async () => undefined,
    getViewerState: () => viewerState,
  });

  assert.equal(
    await controls.highlightBackendDocumentRegions(documentId, [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
    ]),
    false,
  );
  assert.deepEqual(events, ["activate"]);
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(
    lastToast().title,
    "Document is not available in the PDF viewer.",
  );
});

test("citation highlighting reports a missing viewer document resolution", async () => {
  const toastCount = toast.getToasts().length;
  const events: string[] = [];
  const viewerState = openViewerState();
  const { controls } = renderActions({
    adapter: {
      activateViewerDocument: () => {
        events.push("activate");
        return true;
      },
      isViewerDocumentAvailable: () => true,
      scrollToPage: () => events.push("scroll"),
    },
    ensureBackendDocumentOpen: async () => undefined,
    getViewerState: () => viewerState,
  });

  assert.equal(
    await controls.highlightBackendDocumentRegions("missing-document", [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
    ]),
    false,
  );
  assert.deepEqual(events, []);
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(
    lastToast().title,
    "Document is not available in the PDF viewer.",
  );
});

test("citation highlighting opens, activates, scrolls, and paints its focus", async () => {
  const documentId = "backend-doc";
  let viewerState = openViewerState();
  const events: string[] = [];
  const { controls } = renderActions({
    adapter: {
      activateViewerDocument: (viewerDocumentId) => {
        events.push(`activate:${viewerDocumentId}`);
        viewerState = applyViewerActiveDocument(viewerState, viewerDocumentId);
        return true;
      },
      isViewerDocumentAvailable: (viewerDocumentId) =>
        viewerState.openDocumentIds.includes(viewerDocumentId),
      scrollToPage: (viewerDocumentId) =>
        events.push(`scroll:${viewerDocumentId}`),
    },
    annotationPort: {
      createAnnotation: (viewerDocumentId) => {
        events.push(`create:${viewerDocumentId}`);
        return true;
      },
      purgeAnnotation: () => true,
    },
    ensureBackendDocumentOpen: async (backendDocumentId) => {
      events.push(`open:${backendDocumentId}`);
      viewerState = openViewerState(backendDocumentId);
    },
    getViewerState: () => viewerState,
  });

  assert.equal(
    await controls.highlightBackendDocumentRegions(documentId, [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
    ]),
    true,
  );
  assert.deepEqual(events, [
    `open:${documentId}`,
    `activate:${documentId}`,
    `scroll:${documentId}`,
    `create:${documentId}`,
  ]);
});

for (const scenario of [
  {
    expectedEvents: ["activate", "scroll:4"],
    expectedToastType: "warning",
    name: "with a cited page",
    pageIndices: [4],
  },
  {
    expectedEvents: ["activate"],
    expectedToastType: "error",
    name: "without a cited page",
    pageIndices: undefined,
  },
] as const) {
  test(`empty citation geometry ${scenario.name} keeps focus behavior observable`, async () => {
    const toastCount = toast.getToasts().length;
    const documentId = "backend-doc";
    const viewerState = openViewerState(documentId);
    const events: string[] = [];
    const { controls } = renderActions({
      adapter: {
        activateViewerDocument: () => {
          events.push("activate");
          return true;
        },
        isViewerDocumentAvailable: () => true,
        scrollToPage: (_viewerDocumentId, pageIndex) =>
          events.push(`scroll:${pageIndex}`),
      },
      ensureBackendDocumentOpen: async () => undefined,
      getViewerState: () => viewerState,
    });

    assert.equal(
      await controls.highlightBackendDocumentRegions(documentId, [], {
        pageIndices: scenario.pageIndices
          ? [...scenario.pageIndices]
          : undefined,
      }),
      true,
    );
    assert.deepEqual(events, scenario.expectedEvents);
    assert.equal(toast.getToasts().length, toastCount + 1);
    assert.equal(lastToast().type, scenario.expectedToastType);
    assert.equal(
      lastToast().title,
      "No usable highlight geometry was available.",
    );
  });
}

test("navigation to an existing selection preserves all highlights without requiring annotation writes", async () => {
  const documentId = "backend-doc";
  const viewerState = openViewerState(documentId);
  const regions: DrawableHighlightRegion[] = [
    { page_index: 3, bbox_2d: [100, 100, 200, 120] },
  ];
  const pendingOwner = pendingSelectionHighlightOwnerKey("pending-comment");
  const scrolledPages: number[] = [];
  let annotationWrites = 0;
  const { controls, controller } = renderActions({
    adapter: {
      activateViewerDocument: () => true,
      isViewerDocumentAvailable: () => true,
      scrollToPage: (_id, pageIndex) => scrolledPages.push(pageIndex),
    },
    annotationPort: {
      createAnnotation: () => {
        annotationWrites++;
        return true;
      },
      purgeAnnotation: () => {
        annotationWrites++;
        return true;
      },
    },
    ensureBackendDocumentOpen: async () => undefined,
    getViewerState: () => viewerState,
  });
  controller.replaceTransientHighlightOwner(documentId, pendingOwner, regions, {
    contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection,
  });
  await controls.highlightBackendDocumentRegions(documentId, [
    { page_index: 1, bbox_2d: [1, 2, 3, 4] },
  ]);
  const originalHighlights = controller.getTransientHighlightRefs(documentId);
  annotationWrites = 0;
  scrolledPages.length = 0;
  const toastCount = toast.getToasts().length;

  assert.equal(
    (await controls.navigateBackendDocumentRegions(documentId, regions)).status,
    "applied",
  );
  assert.deepEqual(scrolledPages, [3]);
  assert.equal(annotationWrites, 0);
  assert.deepEqual(
    controller.getTransientHighlightRefs(documentId),
    originalHighlights,
  );
  assert.equal(toast.getToasts().length, toastCount);
});

test("citation highlights can scroll to primary page geometry instead of a companion region", async () => {
  const documentId = "backend-doc";
  const viewerState = openViewerState(documentId);
  const scrolledPages: number[] = [];
  const { controls } = renderActions({
    adapter: {
      activateViewerDocument: () => true,
      isViewerDocumentAvailable: () => true,
      scrollToPage: (_viewerDocumentId, pageIndex) => {
        scrolledPages.push(pageIndex);
      },
    },
    ensureBackendDocumentOpen: async () => undefined,
    getViewerState: () => viewerState,
  });

  assert.equal(
    await controls.highlightBackendDocumentRegions(
      documentId,
      [{ page_index: 9, bbox_2d: [1, 2, 3, 4] }],
      {
        navigationPageIndices: [3],
        navigationRegions: [],
        pageIndices: [3, 9],
      },
    ),
    true,
  );
  assert.deepEqual(scrolledPages, [3]);
});

test("citation highlighting reports a refused annotation create and still scrolls", async () => {
  const toastCount = toast.getToasts().length;
  const documentId = "backend-doc";
  const viewerState = openViewerState(documentId);
  const events: string[] = [];
  const { controls } = renderActions({
    adapter: {
      activateViewerDocument: () => true,
      isViewerDocumentAvailable: () => true,
      scrollToPage: () => events.push("scroll"),
    },
    annotationPort: {
      createAnnotation: () => false,
      purgeAnnotation: () => true,
    },
    ensureBackendDocumentOpen: async () => undefined,
    getViewerState: () => viewerState,
  });

  assert.equal(
    await controls.highlightBackendDocumentRegions(documentId, [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
    ]),
    false,
  );
  assert.deepEqual(events, ["scroll"]);
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(lastToast().title, "PDF annotations are still initializing.");
});

test("a deferred citation cannot mutate the viewer after a newer command", async () => {
  let releaseFirstOpen!: () => void;
  const firstOpen = new Promise<void>((resolve) => {
    releaseFirstOpen = resolve;
  });
  const viewerState = openViewerState("citation-a", "citation-b");
  const viewerIdentity = createViewerIdentityTestResolver({
    getViewerState: () => viewerState,
  });
  const events: string[] = [];
  const controller = new TransientHighlightController({
    annotationPort: {
      createAnnotation: (viewerDocumentId) => {
        events.push(`create:${viewerDocumentId}`);
        return true;
      },
      purgeAnnotation: () => true,
    },
    initialOpenDocumentIds: viewerState.openDocumentIds,
    viewerIdentity,
  });
  const focusPorts = {
    adapter: {
      activateViewerDocument: (viewerDocumentId: string) => {
        events.push(`activate:${viewerDocumentId}`);
        return true;
      },
      isViewerDocumentAvailable: () => true,
      scrollToPage: (viewerDocumentId: string) =>
        events.push(`scroll:${viewerDocumentId}`),
    },
    ensureBackendDocumentOpen: async (backendDocumentId: string) => {
      if (backendDocumentId === "citation-a") await firstOpen;
    },
    reportFailure: (failure: unknown) => events.push(`failure:${failure}`),
  };

  const first = controller.highlightBackendDocumentRegions({
    backendDocumentId: "citation-a",
    focusPorts,
    regions: [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
  });
  const second = await controller.highlightBackendDocumentRegions({
    backendDocumentId: "citation-b",
    focusPorts,
    regions: [{ page_index: 1, bbox_2d: [5, 6, 7, 8] }],
  });
  releaseFirstOpen();

  assert.deepEqual(second, { status: "applied" });
  assert.deepEqual(await first, { status: "stale" });
  assert.deepEqual(events, [
    "activate:citation-b",
    "scroll:citation-b",
    "create:citation-b",
  ]);
});

test("clearing citation focus removes only citation geometry and stales deferred focus", async () => {
  const documentId = "citation-a";
  const viewerState = openViewerState(documentId);
  const viewerIdentity = createViewerIdentityTestResolver({
    getViewerState: () => viewerState,
  });
  const releaseOpen = createDeferred<void>();
  const purgedIds: string[] = [];
  const controller = new TransientHighlightController({
    annotationPort: {
      createAnnotation: () => true,
      purgeAnnotation: (_viewerDocumentId, _pageIndex, annotationId) => {
        purgedIds.push(annotationId);
        return true;
      },
    },
    initialOpenDocumentIds: viewerState.openDocumentIds,
    viewerIdentity,
  });
  const pendingOwner = pendingSelectionHighlightOwnerKey("pending-card-1");
  assert.deepEqual(
    controller.replaceTransientHighlightOwner(
      documentId,
      pendingOwner,
      [{ page_index: 1, bbox_2d: [5, 6, 7, 8] }],
      { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
    ),
    { status: "applied" },
  );
  const pendingRefs = controller.getTransientHighlightRefs(
    documentId,
    pendingOwner,
  );
  assert.deepEqual(
    await controller.highlightBackendDocumentRegions({
      backendDocumentId: documentId,
      focusPorts: {
        adapter: {
          activateViewerDocument: () => true,
          isViewerDocumentAvailable: () => true,
          scrollToPage: () => undefined,
        },
        ensureBackendDocumentOpen: async () => undefined,
        reportFailure: (failure) => assert.fail(String(failure)),
      },
      regions: [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
    }),
    { status: "applied" },
  );
  const citationRefs = controller.getTransientHighlightRefs(
    documentId,
    CITATION_FOCUS_HIGHLIGHT_OWNER,
  );
  assert.equal(citationRefs.length, 1);

  const deferredFocus = controller.highlightBackendDocumentRegions({
    backendDocumentId: documentId,
    focusPorts: {
      adapter: {
        activateViewerDocument: () => true,
        isViewerDocumentAvailable: () => true,
        scrollToPage: () => undefined,
      },
      ensureBackendDocumentOpen: async () => await releaseOpen.promise,
      reportFailure: (failure) => assert.fail(String(failure)),
    },
    regions: [{ page_index: 2, bbox_2d: [9, 10, 11, 12] }],
  });

  assert.equal(controller.clearCitationFocusHighlights(), true);
  assert.deepEqual(
    controller.getTransientHighlightRefs(
      documentId,
      CITATION_FOCUS_HIGHLIGHT_OWNER,
    ),
    [],
  );
  assert.deepEqual(
    controller.getTransientHighlightRefs(documentId, pendingOwner),
    pendingRefs,
  );
  assert.deepEqual(
    purgedIds,
    citationRefs.map((ref) => ref.id),
  );

  releaseOpen.resolve();
  assert.deepEqual(await deferredFocus, { status: "stale" });
  assert.deepEqual(
    controller.getTransientHighlightRefs(
      documentId,
      CITATION_FOCUS_HIGHLIGHT_OWNER,
    ),
    [],
  );
});

test("a focus reservation is stale when a newer citation finishes before invocation", async () => {
  const viewerState = openViewerState("citation-a", "citation-b");
  const events: string[] = [];
  const controller = new TransientHighlightController({
    annotationPort: {
      createAnnotation: (viewerDocumentId) => {
        events.push(`create:${viewerDocumentId}`);
        return true;
      },
      purgeAnnotation: () => true,
    },
    initialOpenDocumentIds: viewerState.openDocumentIds,
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });
  const focusPorts = {
    adapter: {
      activateViewerDocument: (viewerDocumentId: string) => {
        events.push(`activate:${viewerDocumentId}`);
        return true;
      },
      isViewerDocumentAvailable: () => true,
      scrollToPage: (viewerDocumentId: string) =>
        events.push(`scroll:${viewerDocumentId}`),
    },
    ensureBackendDocumentOpen: async () => undefined,
    reportFailure: () => events.push("failure"),
  };
  const firstReservation = controller.reserveDocumentHighlightFocus();
  const secondReservation = controller.reserveDocumentHighlightFocus();

  const second = await controller.highlightBackendDocumentRegions({
    backendDocumentId: "citation-b",
    focusPorts,
    focusReservation: secondReservation,
    regions: [{ page_index: 1, bbox_2d: [5, 6, 7, 8] }],
  });
  const first = await controller.highlightBackendDocumentRegions({
    backendDocumentId: "citation-a",
    focusPorts,
    focusReservation: firstReservation,
    regions: [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
  });

  assert.deepEqual(second, { status: "applied" });
  assert.deepEqual(first, { status: "stale" });
  assert.deepEqual(events, [
    "activate:citation-b",
    "scroll:citation-b",
    "create:citation-b",
  ]);
});

for (const ownerMutation of ["replace", "clear"] as const) {
  test(`a deferred citation survives pending-owner ${ownerMutation}`, async () => {
    const viewerState = openViewerState("citation-a", "selection-document");
    const viewerIdentity = createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    });
    const releaseOpen = (() => {
      let resolve!: () => void;
      const promise = new Promise<void>((promiseResolve) => {
        resolve = promiseResolve;
      });
      return { promise, resolve };
    })();
    const focusEvents: string[] = [];
    const pendingOwner = pendingSelectionHighlightOwnerKey("pending-card-1");
    const controller = new TransientHighlightController({
      annotationPort: {
        createAnnotation: () => true,
        purgeAnnotation: () => true,
      },
      initialOpenDocumentIds: viewerState.openDocumentIds,
      viewerIdentity,
    });
    assert.deepEqual(
      controller.replaceTransientHighlightOwner(
        "selection-document",
        pendingOwner,
        [{ page_index: 1, bbox_2d: [5, 6, 7, 8] }],
        { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
      ),
      { status: "applied" },
    );
    const pendingFocus = controller.highlightBackendDocumentRegions({
      backendDocumentId: "citation-a",
      focusPorts: {
        adapter: {
          activateViewerDocument: () => {
            focusEvents.push("activate");
            return true;
          },
          isViewerDocumentAvailable: () => true,
          scrollToPage: () => focusEvents.push("scroll"),
        },
        ensureBackendDocumentOpen: async () => await releaseOpen.promise,
        reportFailure: () => focusEvents.push("failure"),
      },
      regions: [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
    });

    if (ownerMutation === "replace") {
      assert.deepEqual(
        controller.replaceTransientHighlightOwner(
          "selection-document",
          pendingOwner,
          [{ page_index: 2, bbox_2d: [9, 10, 11, 12] }],
          { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
        ),
        { status: "applied" },
      );
    } else {
      assert.equal(
        controller.clearTransientHighlightOwner(
          { type: "viewer", viewerDocumentId: "selection-document" },
          pendingOwner,
        ),
        true,
      );
    }
    releaseOpen.resolve();

    assert.deepEqual(await pendingFocus, { status: "applied" });
    assert.deepEqual(focusEvents, ["activate", "scroll"]);
    assert.equal(
      controller.getTransientHighlightRefs(
        "citation-a",
        CITATION_FOCUS_HIGHLIGHT_OWNER,
      ).length,
      1,
    );
  });
}

test("broad highlight teardown invalidates deferred citation focus", async () => {
  const viewerState = openViewerState("citation-a");
  const releaseOpen = createDeferred<void>();
  const focusEvents: string[] = [];
  const controller = new TransientHighlightController({
    annotationPort: {
      createAnnotation: () => true,
      purgeAnnotation: () => true,
    },
    initialOpenDocumentIds: viewerState.openDocumentIds,
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });
  const pendingFocus = controller.highlightBackendDocumentRegions({
    backendDocumentId: "citation-a",
    focusPorts: {
      adapter: {
        activateViewerDocument: () => {
          focusEvents.push("activate");
          return true;
        },
        isViewerDocumentAvailable: () => true,
        scrollToPage: () => focusEvents.push("scroll"),
      },
      ensureBackendDocumentOpen: async () => await releaseOpen.promise,
      reportFailure: () => focusEvents.push("failure"),
    },
    regions: [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
  });

  controller.clearDocumentHighlights({ type: "all" });
  releaseOpen.resolve();

  assert.deepEqual(await pendingFocus, { status: "stale" });
  assert.deepEqual(focusEvents, []);
});

test("closing an inventory-free document invalidates deferred citation focus", async () => {
  const documentId = "citation-a";
  const viewerState = openViewerState(documentId);
  const releaseOpen = createDeferred<void>();
  const events: string[] = [];
  const controller = new TransientHighlightController({
    annotationPort: {
      createAnnotation: () => {
        events.push("create");
        return true;
      },
      purgeAnnotation: () => true,
    },
    initialOpenDocumentIds: viewerState.openDocumentIds,
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });
  const pendingFocus = controller.highlightBackendDocumentRegions({
    backendDocumentId: documentId,
    focusPorts: {
      adapter: {
        activateViewerDocument: () => {
          events.push("activate");
          return true;
        },
        isViewerDocumentAvailable: () => true,
        scrollToPage: () => events.push("scroll"),
      },
      ensureBackendDocumentOpen: async () => await releaseOpen.promise,
      reportFailure: () => events.push("failure"),
    },
    regions: [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
  });

  controller.reconcileOpenDocuments([]);
  releaseOpen.resolve();

  assert.deepEqual(await pendingFocus, { status: "stale" });
  assert.deepEqual(events, []);
});

test("controller disposal invalidates deferred citation focus", async () => {
  const documentId = "citation-a";
  const viewerState = openViewerState(documentId);
  const releaseOpen = createDeferred<void>();
  const events: string[] = [];
  const controller = new TransientHighlightController({
    annotationPort: {
      createAnnotation: () => {
        events.push("create");
        return true;
      },
      purgeAnnotation: () => true,
    },
    initialOpenDocumentIds: viewerState.openDocumentIds,
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });
  const pendingFocus = controller.highlightBackendDocumentRegions({
    backendDocumentId: documentId,
    focusPorts: {
      adapter: {
        activateViewerDocument: () => {
          events.push("activate");
          return true;
        },
        isViewerDocumentAvailable: () => true,
        scrollToPage: () => events.push("scroll"),
      },
      ensureBackendDocumentOpen: async () => await releaseOpen.promise,
      reportFailure: () => events.push("failure"),
    },
    regions: [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
  });

  controller.dispose();
  releaseOpen.resolve();

  assert.deepEqual(await pendingFocus, { status: "stale" });
  assert.deepEqual(events, []);
});

test("citation adapter replacement stales deferred focus without settling pending highlights", async (t) => {
  const citationDocumentId = "citation-a";
  const selectionDocumentId = "selection-document";
  const viewerState = openViewerState(citationDocumentId, selectionDocumentId);
  const viewerIdentity = createViewerIdentityTestResolver({
    getViewerState: () => viewerState,
  });
  const releaseOpen = createDeferred<void>();
  const events: string[] = [];
  const annotationPort: TransientAnnotationAdapterPort = {
    createAnnotation: (viewerDocumentId) => {
      events.push(`create:${viewerDocumentId}`);
      return true;
    },
    purgeAnnotation: (viewerDocumentId) => {
      events.push(`purge:${viewerDocumentId}`);
      return true;
    },
  };
  const oldAdapter: CitationHighlightAdapterPort = {
    activateViewerDocument: () => {
      events.push("old:activate");
      return true;
    },
    isViewerDocumentAvailable: () => {
      events.push("old:available");
      return true;
    },
    scrollToPage: () => events.push("old:scroll"),
  };
  const newAdapter: CitationHighlightAdapterPort = {
    activateViewerDocument: () => {
      events.push("new:activate");
      return true;
    },
    isViewerDocumentAvailable: () => {
      events.push("new:available");
      return true;
    },
    scrollToPage: () => events.push("new:scroll"),
  };
  const ensureBackendDocumentOpen = async () => await releaseOpen.promise;
  const controller = new TransientHighlightController({
    annotationPort,
    initialOpenDocumentIds: viewerState.openDocumentIds,
    viewerIdentity,
  });
  const pendingOwner = pendingSelectionHighlightOwnerKey("pending-card-1");
  assert.deepEqual(
    controller.replaceTransientHighlightOwner(
      selectionDocumentId,
      pendingOwner,
      [{ page_index: 1, bbox_2d: [5, 6, 7, 8] }],
      { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
    ),
    { status: "applied" },
  );
  const pendingRefs = controller.getTransientHighlightRefs(
    selectionDocumentId,
    pendingOwner,
  );
  events.length = 0;

  const hook = renderHook(
    (props: { adapter: CitationHighlightAdapterPort }) =>
      useDocumentHighlightActions({
        adapter: props.adapter,
        controller,
        ensureBackendDocumentOpen,
      }),
    { initialProps: { adapter: oldAdapter } },
  );
  t.after(() => hook.unmount());
  const retiredHighlight = hook.result.current.highlightBackendDocumentRegions;
  const pendingFocus = controller.highlightBackendDocumentRegions({
    backendDocumentId: citationDocumentId,
    focusPorts: {
      adapter: oldAdapter,
      ensureBackendDocumentOpen,
      reportFailure: () => events.push("failure"),
    },
    regions: [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
  });

  hook.rerender({ adapter: newAdapter });
  assert.equal(
    await retiredHighlight(citationDocumentId, [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
    ]),
    false,
  );
  assert.deepEqual(events, []);
  assert.deepEqual(
    controller.getTransientHighlightRefs(selectionDocumentId, pendingOwner),
    pendingRefs,
  );

  releaseOpen.resolve();
  assert.deepEqual(await pendingFocus, { status: "stale" });
  assert.deepEqual(events, []);
  assert.deepEqual(
    controller.getTransientHighlightRefs(selectionDocumentId, pendingOwner),
    pendingRefs,
  );

  assert.equal(
    await hook.result.current.highlightBackendDocumentRegions(
      citationDocumentId,
      [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
    ),
    true,
  );
  assert.deepEqual(events, [
    "new:available",
    "new:activate",
    "new:scroll",
    `create:${citationDocumentId}`,
  ]);
  assert.deepEqual(
    controller.getTransientHighlightRefs(selectionDocumentId, pendingOwner),
    pendingRefs,
  );
});

test("document-open replacement stales work blocked in the retired operation", async (t) => {
  const documentId = "citation-a";
  const viewerState = openViewerState(documentId);
  const releaseOldOpen = createDeferred<void>();
  const events: string[] = [];
  const adapter: CitationHighlightAdapterPort = {
    activateViewerDocument: () => {
      events.push("activate");
      return true;
    },
    isViewerDocumentAvailable: () => {
      events.push("available");
      return true;
    },
    scrollToPage: () => events.push("scroll"),
  };
  const oldEnsureBackendDocumentOpen = async () => {
    events.push("old:open");
    await releaseOldOpen.promise;
  };
  const newEnsureBackendDocumentOpen = async () => {
    events.push("new:open");
  };
  const controller = new TransientHighlightController({
    annotationPort: {
      createAnnotation: () => {
        events.push("create");
        return true;
      },
      purgeAnnotation: () => true,
    },
    initialOpenDocumentIds: viewerState.openDocumentIds,
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });
  const hook = renderHook(
    (props: {
      ensureBackendDocumentOpen: (backendDocumentId: string) => Promise<void>;
    }) =>
      useDocumentHighlightActions({
        adapter,
        controller,
        ensureBackendDocumentOpen: props.ensureBackendDocumentOpen,
      }),
    {
      initialProps: {
        ensureBackendDocumentOpen: oldEnsureBackendDocumentOpen,
      },
    },
  );
  t.after(() => hook.unmount());
  const retiredHighlight = hook.result.current.highlightBackendDocumentRegions;
  const pendingFocus = controller.highlightBackendDocumentRegions({
    backendDocumentId: documentId,
    focusPorts: {
      adapter,
      ensureBackendDocumentOpen: oldEnsureBackendDocumentOpen,
      reportFailure: () => events.push("failure"),
    },
    regions: [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
  });
  assert.deepEqual(events, ["old:open"]);

  hook.rerender({
    ensureBackendDocumentOpen: newEnsureBackendDocumentOpen,
  });
  assert.equal(
    await retiredHighlight(documentId, [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
    ]),
    false,
  );
  assert.deepEqual(events, ["old:open"]);

  releaseOldOpen.resolve();
  assert.deepEqual(await pendingFocus, { status: "stale" });
  assert.deepEqual(events, ["old:open"]);

  assert.equal(
    await hook.result.current.highlightBackendDocumentRegions(documentId, [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
    ]),
    true,
  );
  assert.deepEqual(events, [
    "old:open",
    "new:open",
    "available",
    "activate",
    "scroll",
    "create",
  ]);
});

test("focus command becomes stale when controller ports change during open", async () => {
  const documentId = "citation-a";
  const viewerState = openViewerState(documentId);
  const releaseOpen = createDeferred<void>();
  const events: string[] = [];
  const oldAnnotationPort: TransientAnnotationAdapterPort = {
    createAnnotation: () => {
      events.push("old:create");
      return true;
    },
    purgeAnnotation: () => true,
  };
  const oldViewerIdentity = createViewerIdentityTestResolver({
    getViewerState: () => viewerState,
  });
  const controller = new TransientHighlightController({
    annotationPort: oldAnnotationPort,
    initialOpenDocumentIds: viewerState.openDocumentIds,
    viewerIdentity: oldViewerIdentity,
  });
  const pendingFocus = controller.highlightBackendDocumentRegions({
    backendDocumentId: documentId,
    focusPorts: {
      adapter: {
        activateViewerDocument: () => {
          events.push("old:activate");
          return true;
        },
        isViewerDocumentAvailable: () => true,
        scrollToPage: () => events.push("old:scroll"),
      },
      ensureBackendDocumentOpen: async () => await releaseOpen.promise,
      reportFailure: () => events.push("old:failure"),
    },
    regions: [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
  });

  controller.updatePorts({
    annotationPort: {
      createAnnotation: () => {
        events.push("new:create");
        return true;
      },
      purgeAnnotation: () => true,
    },
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => viewerState,
    }),
  });
  releaseOpen.resolve();

  assert.deepEqual(await pendingFocus, { status: "stale" });
  assert.deepEqual(events, []);
});

for (const older of ["comment", "citation"] as const) {
  test(`deferred ${older} navigation yields to newer ${older === "comment" ? "citation" : "comment"} navigation`, async () => {
    const viewerState = openViewerState("older", "newer");
    const releaseOpen = createDeferred<void>();
    const events: string[] = [];
    const { controls } = renderActions({
      adapter: {
        activateViewerDocument: (id) => {
          events.push(`activate:${id}`);
          return true;
        },
        isViewerDocumentAvailable: () => true,
        scrollToPage: (id) => events.push(`scroll:${id}`),
      },
      ensureBackendDocumentOpen: async (id) => {
        if (id === "older") await releaseOpen.promise;
      },
      getViewerState: () => viewerState,
    });
    const regions: DrawableHighlightRegion[] = [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
    ];
    const pending =
      older === "comment"
        ? controls.navigateBackendDocumentRegions("older", regions)
        : controls.highlightBackendDocumentRegions("older", regions);
    if (older === "comment") {
      assert.equal(
        await controls.highlightBackendDocumentRegions("newer", regions),
        true,
      );
    } else {
      assert.equal(
        (await controls.navigateBackendDocumentRegions("newer", regions))
          .status,
        "applied",
      );
    }
    releaseOpen.resolve();
    assert.deepEqual(
      await pending,
      older === "comment" ? { status: "stale" } : false,
    );
    assert.deepEqual(events, ["activate:newer", "scroll:newer"]);
  });
}

for (const invalidate of ["close", "dispose"] as const) {
  test(`${invalidate} invalidates deferred comment navigation`, async () => {
    const viewerState = openViewerState("comment");
    const releaseOpen = createDeferred<void>();
    const events: string[] = [];
    const { controls, controller } = renderActions({
      adapter: {
        activateViewerDocument: () => {
          events.push("activate");
          return true;
        },
        isViewerDocumentAvailable: () => true,
        scrollToPage: () => events.push("scroll"),
      },
      ensureBackendDocumentOpen: async () => await releaseOpen.promise,
      getViewerState: () => viewerState,
    });
    const pending = controls.navigateBackendDocumentRegions("comment", [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
    ]);
    if (invalidate === "close") controller.reconcileOpenDocuments([]);
    else controller.dispose();
    releaseOpen.resolve();
    assert.deepEqual(await pending, { status: "stale" });
    assert.deepEqual(events, []);
  });
}

test("comment navigation reopens while annotation creation is unavailable", async () => {
  let viewerState = openViewerState();
  const events: string[] = [];
  const { controls } = renderActions({
    adapter: {
      activateViewerDocument: (id) => {
        events.push(`activate:${id}`);
        return true;
      },
      isViewerDocumentAvailable: () => true,
      scrollToPage: (id, page) => events.push(`scroll:${id}:${page}`),
    },
    annotationPort: {
      createAnnotation: () =>
        assert.fail("navigation must not create annotations"),
      purgeAnnotation: () =>
        assert.fail("navigation must not clear annotations"),
    },
    ensureBackendDocumentOpen: async (id) => {
      events.push(`open:${id}`);
      viewerState = openViewerState(id);
    },
    getViewerState: () => viewerState,
  });
  assert.deepEqual(
    await controls.navigateBackendDocumentRegions("reopened", [], {
      pageIndices: [2],
    }),
    {
      status: "applied",
      viewerDocumentId: "reopened",
    },
  );
  assert.deepEqual(events, [
    "open:reopened",
    "activate:reopened",
    "scroll:reopened:2",
  ]);
});

test("citations with empty primary page hints still scroll to the companion page", async () => {
  const viewerState = openViewerState("citation");
  const pages: number[] = [];
  const { controls } = renderActions({
    adapter: {
      activateViewerDocument: () => true,
      isViewerDocumentAvailable: () => true,
      scrollToPage: (_id, page) => pages.push(page),
    },
    ensureBackendDocumentOpen: async () => undefined,
    getViewerState: () => viewerState,
  });
  assert.equal(
    await controls.highlightBackendDocumentRegions("citation", [], {
      navigationRegions: [],
      navigationPageIndices: [],
      pageIndices: [7],
    }),
    true,
  );
  assert.deepEqual(pages, [7]);
  assert.equal(lastToast().type, "warning");
});

test("an older document open cannot auto-activate after newer navigation", async () => {
  const viewerState = openViewerState("older", "newer");
  const releaseOpen = createDeferred<void>();
  const events: string[] = [];
  const { controls } = renderActions({
    adapter: {
      activateViewerDocument: (id) => {
        events.push(`activate:${id}`);
        return true;
      },
      isViewerDocumentAvailable: () => true,
      scrollToPage: (id) => events.push(`scroll:${id}`),
    },
    ensureBackendDocumentOpen: (backendDocumentId) =>
      ensureProjectDocumentOpen({
        backendDocumentId,
        projectDocuments: [documentFixture("older"), documentFixture("newer")],
        isBackendDocumentOpen: () => false,
        openBackendDocument: async (document, options) => {
          if (document.id === "older") await releaseOpen.promise;
          if (options?.autoActivate !== false)
            events.push(`activate:${document.id}`);
        },
      }),
    getViewerState: () => viewerState,
  });
  const regions: DrawableHighlightRegion[] = [
    { page_index: 0, bbox_2d: [1, 2, 3, 4] },
  ];
  const pending = controls.navigateBackendDocumentRegions("older", regions);
  assert.equal(
    await controls.highlightBackendDocumentRegions("newer", regions),
    true,
  );
  releaseOpen.resolve();
  assert.deepEqual(await pending, { status: "stale" });
  assert.deepEqual(events, ["activate:newer", "scroll:newer"]);
});
