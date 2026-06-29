import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import { renderToString } from "react-dom/server";

import { PAGE_RESTORE_STALE_EVENT_WINDOW_MS } from "./pdf-viewer/page-restore-state";
import { useViewerDocuments } from "./pdf-viewer/use-viewer-documents";
import { createRef } from "./pdf-viewer-test-utils";

function installViewerTimingWindow({
  requestAnimationFrame,
}: {
  requestAnimationFrame: (callback: FrameRequestCallback) => number;
}) {
  const originalWindowDescriptor = Object.getOwnPropertyDescriptor(
    globalThis,
    "window",
  );
  let nextTimeoutId = 1;
  const timeoutCallbacks = new Map<number, TimerHandler>();

  Object.defineProperty(globalThis, "window", {
    configurable: true,
    value: {
      clearTimeout: (timeoutId: number) => {
        timeoutCallbacks.delete(timeoutId);
      },
      requestAnimationFrame,
      setTimeout: (callback: TimerHandler) => {
        const timeoutId = nextTimeoutId;
        nextTimeoutId += 1;
        timeoutCallbacks.set(timeoutId, callback);
        return timeoutId;
      },
    },
  });

  return () => {
    if (originalWindowDescriptor) {
      Object.defineProperty(globalThis, "window", originalWindowDescriptor);
    } else {
      delete (globalThis as { window?: Window }).window;
    }
  };
}

test("restoring a non-page-one target ignores the immediate stale page-one report", () => {
  const scrollCalls: Array<{ documentId: string; pageNumber: number }> = [];
  const scroll = {
    forDocument: (documentId: string) => ({
      getCurrentPage: () => 1,
      scrollToPage: ({ pageNumber }: { pageNumber: number }) => {
        scrollCalls.push({ documentId, pageNumber });
      },
    }),
  } as unknown as ScrollCapability;
  let documents!: ReturnType<typeof useViewerDocuments>;

  const restoreWindow = installViewerTimingWindow({
    requestAnimationFrame: (callback) => {
      callback(0);
      return 1;
    },
  });
  try {
    function Harness() {
      documents = useViewerDocuments({ scrollRef: createRef(scroll) });
      return null;
    }

    renderToString(createElement(Harness));

    documents.restoreDocumentPage("doc-1", 4);
    assert.deepEqual(scrollCalls, [{ documentId: "doc-1", pageNumber: 4 }]);
    assert.equal(documents.currentPageByDocumentRef.current["doc-1"], 4);

    documents.handleDocumentPageChange("doc-1", 1);
    assert.equal(documents.currentPageByDocumentRef.current["doc-1"], 4);

    documents.handleDocumentPageChange("doc-1", 2);
    assert.equal(documents.currentPageByDocumentRef.current["doc-1"], 2);
  } finally {
    restoreWindow();
  }
});

test("non-page-one report before pending restore attempt does not cancel restore", () => {
  const scrollCalls: Array<{ documentId: string; pageNumber: number }> = [];
  const animationFrames: FrameRequestCallback[] = [];
  const scroll = {
    forDocument: (documentId: string) => ({
      getCurrentPage: () => 1,
      scrollToPage: ({ pageNumber }: { pageNumber: number }) => {
        scrollCalls.push({ documentId, pageNumber });
      },
    }),
  } as unknown as ScrollCapability;
  let documents!: ReturnType<typeof useViewerDocuments>;

  const restoreWindow = installViewerTimingWindow({
    requestAnimationFrame: (callback) => {
      animationFrames.push(callback);
      return animationFrames.length;
    },
  });
  try {
    function Harness() {
      documents = useViewerDocuments({ scrollRef: createRef(scroll) });
      return null;
    }

    renderToString(createElement(Harness));

    documents.restoreDocumentPage("doc-1", 4);
    assert.deepEqual(scrollCalls, []);

    documents.handleDocumentPageChange("doc-1", 2);
    assert.deepEqual(scrollCalls, []);
    assert.equal(documents.currentPageByDocumentRef.current["doc-1"], 4);

    const [attemptRestore] = animationFrames;
    assert.ok(attemptRestore);
    attemptRestore(0);

    assert.deepEqual(scrollCalls, [{ documentId: "doc-1", pageNumber: 4 }]);
    assert.equal(documents.currentPageByDocumentRef.current["doc-1"], 4);
  } finally {
    restoreWindow();
  }
});

test("page-one reports are accepted after the restore guard expires", (t) => {
  let nowMs = 1000;
  t.mock.method(Date, "now", () => nowMs);
  const scrollCalls: Array<{ documentId: string; pageNumber: number }> = [];
  const scroll = {
    forDocument: (documentId: string) => ({
      getCurrentPage: () => 1,
      scrollToPage: ({ pageNumber }: { pageNumber: number }) => {
        scrollCalls.push({ documentId, pageNumber });
      },
    }),
  } as unknown as ScrollCapability;
  let documents!: ReturnType<typeof useViewerDocuments>;

  const restoreWindow = installViewerTimingWindow({
    requestAnimationFrame: (callback) => {
      callback(0);
      return 1;
    },
  });
  try {
    function Harness() {
      documents = useViewerDocuments({ scrollRef: createRef(scroll) });
      return null;
    }

    renderToString(createElement(Harness));

    documents.restoreDocumentPage("doc-1", 4);
    nowMs = 1000 + PAGE_RESTORE_STALE_EVENT_WINDOW_MS - 1;
    documents.handleDocumentPageChange("doc-1", 1);
    assert.equal(documents.currentPageByDocumentRef.current["doc-1"], 4);

    nowMs = 1000 + PAGE_RESTORE_STALE_EVENT_WINDOW_MS;
    documents.handleDocumentPageChange("doc-1", 1);
    assert.equal(documents.currentPageByDocumentRef.current["doc-1"], 1);
  } finally {
    restoreWindow();
  }
});

test("clearing page restore runtime makes late closed-document reports inert", () => {
  const scroll = {
    forDocument: () => ({
      getCurrentPage: () => 1,
      scrollToPage: () => {},
    }),
  } as unknown as ScrollCapability;
  let documents!: ReturnType<typeof useViewerDocuments>;

  const restoreWindow = installViewerTimingWindow({
    requestAnimationFrame: (callback) => {
      callback(0);
      return 1;
    },
  });
  try {
    function Harness() {
      documents = useViewerDocuments({ scrollRef: createRef(scroll) });
      return null;
    }

    renderToString(createElement(Harness));

    documents.restoreDocumentPage("doc-1", 4);
    documents.clearDocumentPageRestoreRuntime("doc-1");
    documents.resetViewerRuntimeState();
    documents.handleDocumentPageChange("doc-1", 1);

    assert.equal(
      documents.currentPageByDocumentRef.current["doc-1"],
      undefined,
    );
  } finally {
    restoreWindow();
  }
});
