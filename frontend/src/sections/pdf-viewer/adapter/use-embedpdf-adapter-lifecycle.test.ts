import "@/test/dom-test-setup";

import { act } from "@testing-library/react";
import assert from "node:assert/strict";
import { test } from "node:test";

import { documentFixture, waitFor } from "@/sections/pdf-viewer/test-utils";
import { PdfWorkspaceHydrationCoordinator } from "@/sections/pdf-viewer/workspace/pdf-workspace-hydration-coordinator";
import {
  createFirstDocumentAutoActivatingManager,
  createScrollHarness,
} from "./use-embedpdf-adapter-page-restore-test-support";
import {
  createStatefulDocumentManager,
  fileBackedBy,
  installPdfFetch,
  renderLiveAdapterHarness,
  runAfterViewerReady,
} from "./use-embedpdf-adapter-test-utils";
import type {
  AnnotationCapability,
  AnnotationEvent,
} from "./embedpdf-capabilities";

test("annotation loaded events publish highlight readiness without replacing the port", async () => {
  let publishAnnotationEvent: (event: AnnotationEvent) => void = () => {
    assert.fail("Annotation listener was not registered.");
  };
  const annotation: AnnotationCapability = {
    forDocument: () => ({ createAnnotation: () => undefined }),
    onAnnotationEvent: (listener) => {
      publishAnnotationEvent = listener;
      return () => undefined;
    },
  };
  const harness = renderLiveAdapterHarness({
    annotation,
    docManager: createStatefulDocumentManager(),
  });
  const initialPort = harness.adapter.transientAnnotationPort;

  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openLocalBuffer({
      file: fileBackedBy(new Uint8Array([1]).buffer),
      fileName: "document-a.pdf",
      tempId: "document-a",
    }),
  );
  assert.equal(harness.adapter.annotationCapabilityRevision, 0);
  act(() => publishAnnotationEvent({ type: "changed" }));
  assert.equal(harness.adapter.annotationCapabilityRevision, 0);
  act(() =>
    publishAnnotationEvent({ documentId: "document-a", type: "loaded" }),
  );

  assert.equal(harness.adapter.annotationCapabilityRevision, 1);
  assert.equal(harness.adapter.transientAnnotationPort, initialPort);
  harness.unmount();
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
            document?.source === "project" && document.id === backendDocumentId
          );
        }) ?? null
      );
    },
    reportFailure: (failure) => failures.push(failure),
  });
  act(() => {
    coordinator.offerDesiredState({
      kind: "target",
      targetKey: "cold-thread",
      scope: {
        apiUrl: "http://api.test",
        projectId: "project-1",
        threadId: "thread-1",
      },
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
  });
  await waitFor(() => assert.equal(harness.adapter.viewerMount.enabled, true));
  await act(async () => {
    harness.markViewerReady();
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
      assert.equal(scroll.getCurrentPage("saved-active"), 1);
      assert.equal(scroll.getPhysicalPage("saved-active"), 1);
    });
  });

  const preLayoutScrollCount = scroll.scrollCalls.length;
  scroll.triggerLayoutReady({
    documentId: "saved-active",
    pageNumber: 1,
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
