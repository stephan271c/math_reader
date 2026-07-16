import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { act } from "@testing-library/react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";

import { documentFixture, waitFor } from "@/sections/pdf-viewer/test-utils";
import { PdfWorkspaceHydrationCoordinator } from "@/sections/pdf-viewer/workspace/pdf-workspace-hydration-coordinator";
import {
  createStatefulDocumentManager,
  installPdfFetch,
  renderLiveAdapterHarness,
  runAfterViewerReady,
} from "./use-embedpdf-adapter-test-utils";

type PageEvent = { documentId: string; pageNumber: number };

function createScrollHarness(): {
  failNextScroll: (documentId: string, error: unknown) => void;
  getCurrentPage: (documentId: string) => number;
  getPhysicalPage: (documentId: string) => number;
  scroll: ScrollCapability;
  scrollCalls: Array<{ documentId: string; pageNumber: number }>;
  triggerLayoutReady: (event: PageEvent) => void;
  triggerPageChange: (event: PageEvent) => void;
} {
  const currentPages: Record<string, number> = {};
  const physicalPages: Record<string, number> = {};
  const layoutReadyDocuments = new Set<string>();
  const layoutReadyListeners: Array<(event: PageEvent) => void> = [];
  const pageChangeListeners: Array<(event: PageEvent) => void> = [];
  const scrollCalls: Array<{ documentId: string; pageNumber: number }> = [];
  const scrollFailures = new Map<string, unknown>();
  const scroll = {
    forDocument: (documentId: string) => ({
      getCurrentPage: () => currentPages[documentId] ?? 1,
      scrollToPage: ({ pageNumber }: { pageNumber: number }) => {
        if (scrollFailures.has(documentId)) {
          const error = scrollFailures.get(documentId);
          scrollFailures.delete(documentId);
          throw error;
        }
        scrollCalls.push({ documentId, pageNumber });
        currentPages[documentId] = pageNumber;
        if (layoutReadyDocuments.has(documentId)) {
          physicalPages[documentId] = pageNumber;
        }
      },
    }),
    onLayoutReady: (listener: (event: PageEvent) => void) => {
      layoutReadyListeners.push(listener);
      return () => {};
    },
    onPageChange: (listener: (event: PageEvent) => void) => {
      pageChangeListeners.push(listener);
      return () => {};
    },
  } as unknown as ScrollCapability;

  return {
    failNextScroll: (documentId, error) => {
      scrollFailures.set(documentId, error);
    },
    getCurrentPage: (documentId) => currentPages[documentId] ?? 1,
    getPhysicalPage: (documentId) => physicalPages[documentId] ?? 1,
    scroll,
    scrollCalls,
    triggerLayoutReady: (event) => {
      act(() => {
        currentPages[event.documentId] = event.pageNumber;
        layoutReadyDocuments.add(event.documentId);
        layoutReadyListeners.forEach((listener) => listener(event));
      });
    },
    triggerPageChange: (event) => {
      act(() => {
        currentPages[event.documentId] = event.pageNumber;
        physicalPages[event.documentId] = event.pageNumber;
        pageChangeListeners.forEach((listener) => listener(event));
      });
    },
  };
}

function createFirstDocumentAutoActivatingManager(): ReturnType<
  typeof createStatefulDocumentManager
> {
  const manager = createStatefulDocumentManager();
  return {
    ...manager,
    openDocumentBuffer: (options) => {
      const task = manager.openDocumentBuffer(options);
      return {
        toPromise: async () => {
          await task.toPromise?.();
          if (!manager.getActiveDocumentId() && options.documentId) {
            manager.setActiveDocument(options.documentId);
          }
        },
      };
    },
  };
}

test("PDF adapter keeps a cold restore pending until a layout-backed retry confirms it and then accepts page one", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  let open!: Promise<void>;
  act(() => {
    open = harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 4 },
    );
  });
  await waitFor(() => assert.equal(harness.adapter.viewerMount.enabled, true));
  act(() => harness.markViewerReady());

  await waitFor(() => {
    assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
      "backend-doc",
    ]);
    assert.equal(
      harness.adapter.snapshot.viewerState.activeDocumentId,
      "backend-doc",
    );
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["backend-doc"],
      undefined,
    );
    assert.equal(scroll.getCurrentPage("backend-doc"), 4);
    assert.equal(scroll.getPhysicalPage("backend-doc"), 1);
    assert.equal(scroll.scrollCalls.length > 0, true);
  });

  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 1 });
  assert.equal(
    harness.adapter.snapshot.currentPageByDocument["backend-doc"],
    undefined,
  );

  const preLayoutScrollCount = scroll.scrollCalls.length;
  scroll.triggerLayoutReady({ documentId: "backend-doc", pageNumber: 4 });
  assert.equal(scroll.scrollCalls.length > preLayoutScrollCount, true);
  assert.equal(scroll.getPhysicalPage("backend-doc"), 4);
  await act(async () => open);

  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["backend-doc"],
      4,
    );
    assert.equal(scroll.getCurrentPage("backend-doc"), 4);
    assert.equal(scroll.getPhysicalPage("backend-doc"), 4);
  });

  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 1 });
  await waitFor(() =>
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["backend-doc"],
      1,
    ),
  );
});

test("PDF adapter replaces a cold pending restore with the newest page", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  let firstOpen!: Promise<void>;
  act(() => {
    firstOpen = harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 5 },
    );
  });
  await waitFor(() => assert.equal(harness.adapter.viewerMount.enabled, true));
  act(() => harness.markViewerReady());

  await waitFor(() => {
    assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
      "backend-doc",
    ]);
  });

  let replacementOpen!: Promise<void>;
  act(() => {
    replacementOpen = harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 9 },
    );
  });

  scroll.triggerLayoutReady({ documentId: "backend-doc", pageNumber: 1 });
  await act(async () => {
    await firstOpen;
    await replacementOpen;
  });

  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["backend-doc"],
      9,
    );
  });
  assert.equal(
    scroll.scrollCalls.some(
      (call) => call.documentId === "backend-doc" && call.pageNumber === 9,
    ),
    true,
  );
});

test("empty-viewer hydration opens and focuses the active PDF without background layout", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createFirstDocumentAutoActivatingManager(),
    scroll: scroll.scroll,
  });

  const failures: unknown[] = [];
  const backgroundDocument = documentFixture("saved-background");
  const activeDocument = documentFixture("saved-active");
  const coordinator = new PdfWorkspaceHydrationCoordinator({
    activateDocument: harness.adapter.actions.activateDocument,
    getViewerSnapshot: harness.adapter.selectors.getViewerSnapshot,
    openDocument: harness.adapter.actions.openBackendDocument,
    openViewerDocumentIdForBackendId: (backendDocumentId) => {
      const snapshot = harness.adapter.selectors.getViewerState();
      return (
        snapshot.openDocumentIds.find((documentId) => {
          const document = snapshot.documents[documentId];
          return (
            document?.source === "project" &&
            document.backendDocumentId === backendDocumentId
          );
        }) ?? null
      );
    },
    reportFailure: (failure) => failures.push(failure),
  });
  coordinator.offerDesiredState({
    kind: "target",
    targetKey: "cold-thread",
    apiUrl: "http://api.test",
    projectId: "project-1",
    threadId: "thread-1",
    hydrationScopeKey: "scope-1",
    source: "thread-workspace",
    documents: [
      {
        document: backgroundDocument,
        options: { autoActivate: false, initialPageNumber: 6 },
      },
      {
        document: activeDocument,
        options: { autoActivate: false, initialPageNumber: 73 },
      },
    ],
    desiredActiveDocumentId: activeDocument.id,
  });
  await waitFor(() => assert.equal(harness.adapter.viewerMount.enabled, true));
  act(() => harness.markViewerReady());

  await waitFor(() => {
    assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
      "saved-background",
      "saved-active",
    ]);
    assert.equal(
      harness.adapter.snapshot.viewerState.activeDocumentId,
      "saved-active",
    );
    assert.equal(coordinator.getSnapshot().status, "reconciling");
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["saved-active"],
      undefined,
    );
    assert.equal(scroll.getCurrentPage("saved-active"), 73);
    assert.equal(scroll.getPhysicalPage("saved-active"), 1);
  });

  const preLayoutScrollCount = scroll.scrollCalls.length;
  scroll.triggerLayoutReady({
    documentId: "saved-active",
    pageNumber: 73,
  });
  assert.equal(scroll.scrollCalls.length > preLayoutScrollCount, true);
  assert.equal(scroll.getPhysicalPage("saved-active"), 73);

  await waitFor(() => {
    assert.equal(coordinator.getSnapshot().status, "hydrated");
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["saved-active"],
      73,
    );
    assert.equal(scroll.getCurrentPage("saved-active"), 73);
    assert.equal(scroll.getPhysicalPage("saved-active"), 73);
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["saved-background"],
      undefined,
    );
    assert.deepEqual(failures, []);
  });
});

test("PDF adapter clears a failed background seed so later page navigation is published", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openBackendDocument(documentFixture("active-doc")),
  );
  await act(async () => {
    await harness.adapter.actions.openBackendDocument(
      documentFixture("background-doc"),
      { autoActivate: false, initialPageNumber: 6 },
    );
  });
  await waitFor(() =>
    assert.equal(
      scroll.scrollCalls.some(
        (call) => call.documentId === "background-doc" && call.pageNumber === 6,
      ),
      true,
    ),
  );

  scroll.failNextScroll(
    "background-doc",
    new Error("layout-backed seed failed"),
  );
  scroll.triggerLayoutReady({ documentId: "background-doc", pageNumber: 1 });
  scroll.triggerPageChange({ documentId: "background-doc", pageNumber: 3 });

  await waitFor(() =>
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["background-doc"],
      3,
    ),
  );
  assert.equal(
    harness.adapter.snapshot.viewerState.activeDocumentId,
    "active-doc",
  );
});

test("PDF adapter preserves established layout readiness after a late repeated document-open event", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const baseDocManager = createStatefulDocumentManager();
  let repeatDocumentOpened: () => void = () => {
    assert.fail("Document-open listener was not registered.");
  };
  const docManager = {
    ...baseDocManager,
    onDocumentOpened: (
      listener: Parameters<typeof baseDocManager.onDocumentOpened>[0],
    ) => {
      const unsubscribe = baseDocManager.onDocumentOpened(listener);
      repeatDocumentOpened = () =>
        listener({
          id: "backend-doc",
          name: "backend-doc.pdf",
          status: "loaded",
          error: null,
        });
      return unsubscribe;
    },
  };
  const harness = renderLiveAdapterHarness({
    docManager,
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openBackendDocument(documentFixture("backend-doc")),
  );
  scroll.triggerLayoutReady({ documentId: "backend-doc", pageNumber: 1 });
  act(() => repeatDocumentOpened());

  await act(async () => {
    await harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 8 },
    );
  });

  assert.equal(
    harness.adapter.snapshot.currentPageByDocument["backend-doc"],
    8,
  );
  assert.equal(scroll.getPhysicalPage("backend-doc"), 8);
});

test("PDF adapter restores an already-open backend document without activating it", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, async () => {
    await harness.adapter.actions.openBackendDocument(
      documentFixture("background-doc"),
    );
    await harness.adapter.actions.openBackendDocument(
      documentFixture("active-doc"),
    );
  });
  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.viewerState.activeDocumentId,
      "active-doc",
    );
  });

  await act(async () => {
    await harness.adapter.actions.openBackendDocument(
      documentFixture("background-doc"),
      { autoActivate: false, initialPageNumber: 6 },
    );
  });

  assert.equal(
    harness.adapter.snapshot.currentPageByDocument["background-doc"],
    1,
  );
  assert.equal(
    harness.adapter.snapshot.viewerState.activeDocumentId,
    "active-doc",
  );

  scroll.triggerLayoutReady({
    documentId: "background-doc",
    pageNumber: 1,
  });
  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["background-doc"],
      6,
    );
    assert.equal(
      harness.adapter.snapshot.viewerState.activeDocumentId,
      "active-doc",
    );
  });
  assert.equal(
    scroll.scrollCalls.some(
      (call) => call.documentId === "background-doc" && call.pageNumber === 6,
    ),
    true,
  );
});

test("PDF adapter restores the known page on reactivation and accepts later page one navigation", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openBackendDocument(
      documentFixture("background-doc"),
    ),
  );
  scroll.triggerLayoutReady({
    documentId: "background-doc",
    pageNumber: 4,
  });
  await waitFor(() =>
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["background-doc"],
      4,
    ),
  );

  await act(async () => {
    await harness.adapter.actions.openBackendDocument(
      documentFixture("active-doc"),
    );
  });
  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.viewerState.activeDocumentId,
      "active-doc",
    );
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["background-doc"],
      4,
    );
  });

  const scrollCallCountBeforeActivation = scroll.scrollCalls.length;
  act(() => {
    harness.adapter.actions.activateDocument("background-doc");
  });

  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.viewerState.activeDocumentId,
      "background-doc",
    );
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["background-doc"],
      4,
    );
    assert.equal(
      scroll.scrollCalls.length > scrollCallCountBeforeActivation,
      true,
    );
  });

  scroll.triggerPageChange({
    documentId: "background-doc",
    pageNumber: 1,
  });
  await waitFor(() =>
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["background-doc"],
      1,
    ),
  );
});

test("PDF adapter ignores late page reports for closed backend documents", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openBackendDocument(documentFixture("backend-doc")),
  );
  scroll.triggerLayoutReady({ documentId: "backend-doc", pageNumber: 4 });

  await waitFor(() => {
    assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
      "backend-doc",
    ]);
    assert.equal(
      harness.adapter.snapshot.viewerState.activeDocumentId,
      "backend-doc",
    );
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["backend-doc"],
      4,
    );
  });

  await act(async () => {
    await harness.adapter.actions.closeDocument("backend-doc");
  });
  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 9 });

  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.viewerState.openDocumentIds.includes(
        "backend-doc",
      ),
      false,
    );
    assert.equal(
      harness.adapter.snapshot.viewerState.documents["backend-doc"],
      undefined,
    );
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["backend-doc"],
      undefined,
    );
  });
});
