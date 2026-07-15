import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { act } from "@testing-library/react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";

import { documentFixture, waitFor } from "@/sections/pdf-viewer/test-utils";
import { PAGE_RESTORE_STALE_EVENT_WINDOW_MS } from "./page-restore-state";
import {
  createStatefulDocumentManager,
  installPdfFetch,
  renderLiveAdapterHarness,
  runAfterViewerReady,
} from "./use-embedpdf-adapter-test-utils";

type PageEvent = { documentId: string; pageNumber: number };

function createScrollHarness(): {
  scroll: ScrollCapability;
  scrollCalls: Array<{ documentId: string; pageNumber: number }>;
  triggerLayoutReady: (event: PageEvent) => void;
  triggerPageChange: (event: PageEvent) => void;
} {
  const currentPages: Record<string, number> = {};
  const layoutReadyListeners: Array<(event: PageEvent) => void> = [];
  const pageChangeListeners: Array<(event: PageEvent) => void> = [];
  const scrollCalls: Array<{ documentId: string; pageNumber: number }> = [];
  const scroll = {
    forDocument: (documentId: string) => ({
      getCurrentPage: () => currentPages[documentId] ?? 1,
      scrollToPage: ({ pageNumber }: { pageNumber: number }) => {
        currentPages[documentId] = pageNumber;
        scrollCalls.push({ documentId, pageNumber });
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
    scroll,
    scrollCalls,
    triggerLayoutReady: (event) => {
      act(() => {
        layoutReadyListeners.forEach((listener) => listener(event));
      });
    },
    triggerPageChange: (event) => {
      act(() => {
        currentPages[event.documentId] = event.pageNumber;
        pageChangeListeners.forEach((listener) => listener(event));
      });
    },
  };
}

test("PDF adapter restored backend page ignores immediate stale page-one reports and accepts later page changes", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 4 },
    ),
  );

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
  assert.deepEqual(scroll.scrollCalls, [
    { documentId: "backend-doc", pageNumber: 4 },
  ]);

  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 1 });

  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["backend-doc"],
      4,
    );
  });

  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 2 });

  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["backend-doc"],
      2,
    );
  });
});

test("PDF adapter accepts page one reports after the stale restore guard expires", async (t) => {
  installPdfFetch(t);
  let nowMs = 10_000;
  t.mock.method(Date, "now", () => nowMs);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 4 },
    ),
  );

  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["backend-doc"],
      4,
    );
  });

  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 1 });

  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["backend-doc"],
      4,
    );
  });

  nowMs += PAGE_RESTORE_STALE_EVENT_WINDOW_MS + 1;
  scroll.triggerPageChange({ documentId: "backend-doc", pageNumber: 1 });

  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["backend-doc"],
      1,
    );
  });
});

test("PDF adapter layout-ready restore keeps the requested target page", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 5 },
    ),
  );

  await waitFor(() => {
    assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
      "backend-doc",
    ]);
  });

  scroll.triggerLayoutReady({ documentId: "backend-doc", pageNumber: 1 });

  await waitFor(() => {
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["backend-doc"],
      5,
    );
  });
  assert.equal(
    scroll.scrollCalls.some(
      (call) => call.documentId === "backend-doc" && call.pageNumber === 5,
    ),
    true,
  );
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
  await waitFor(() => {
    assert.deepEqual(scroll.scrollCalls, [
      { documentId: "background-doc", pageNumber: 6 },
    ]);
  });
});

test("PDF adapter preserves the known page when reactivating an open document", async (t) => {
  installPdfFetch(t);
  let nowMs = 10_000;
  t.mock.method(Date, "now", () => nowMs);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, async () => {
    await harness.adapter.actions.openBackendDocument(
      documentFixture("background-doc"),
      { initialPageNumber: 4 },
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
    assert.equal(
      harness.adapter.snapshot.currentPageByDocument["background-doc"],
      4,
    );
  });

  nowMs += PAGE_RESTORE_STALE_EVENT_WINDOW_MS + 1;
  act(() => {
    harness.adapter.actions.activateDocument("background-doc");
  });
  scroll.triggerPageChange({
    documentId: "background-doc",
    pageNumber: 1,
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
  });
});

test("PDF adapter ignores late page reports for closed backend documents", async (t) => {
  installPdfFetch(t);
  const scroll = createScrollHarness();
  const harness = renderLiveAdapterHarness({
    docManager: createStatefulDocumentManager(),
    scroll: scroll.scroll,
  });

  await runAfterViewerReady(harness, () =>
    harness.adapter.actions.openBackendDocument(
      documentFixture("backend-doc"),
      { initialPageNumber: 4 },
    ),
  );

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
