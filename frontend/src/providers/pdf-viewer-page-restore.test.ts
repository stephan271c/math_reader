import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import { renderToString } from "react-dom/server";

import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { useViewerDocuments } from "./pdf-viewer/use-viewer-documents";
import { createRef } from "./pdf-viewer-test-utils";

test("restoring a non-page-one target ignores the immediate stale page-one report", () => {
  const originalWindowDescriptor = Object.getOwnPropertyDescriptor(
    globalThis,
    "window",
  );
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

  Object.defineProperty(globalThis, "window", {
    configurable: true,
    value: {
      clearTimeout: globalThis.clearTimeout,
      requestAnimationFrame: (callback: FrameRequestCallback) => {
        callback(0);
        return 1;
      },
      setTimeout: globalThis.setTimeout,
    },
  });
  try {
    useWorkspaceStateStore.setState({
      currentPageByDocument: {},
    });

    function Harness() {
      documents = useViewerDocuments({ scrollRef: createRef(scroll) });
      return null;
    }

    renderToString(createElement(Harness));

    documents.restoreDocumentPage("doc-1", 4);
    assert.deepEqual(scrollCalls, [{ documentId: "doc-1", pageNumber: 4 }]);
    assert.equal(
      useWorkspaceStateStore.getState().currentPageByDocument["doc-1"],
      4,
    );

    documents.handleDocumentPageChange("doc-1", 1);
    assert.equal(
      useWorkspaceStateStore.getState().currentPageByDocument["doc-1"],
      4,
    );

    documents.handleDocumentPageChange("doc-1", 2);
    assert.equal(
      useWorkspaceStateStore.getState().currentPageByDocument["doc-1"],
      2,
    );
  } finally {
    if (originalWindowDescriptor) {
      Object.defineProperty(globalThis, "window", originalWindowDescriptor);
    } else {
      delete (globalThis as { window?: Window }).window;
    }
  }
});

test("non-page-one report before pending restore attempt does not cancel restore", () => {
  const originalWindowDescriptor = Object.getOwnPropertyDescriptor(
    globalThis,
    "window",
  );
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

  Object.defineProperty(globalThis, "window", {
    configurable: true,
    value: {
      clearTimeout: globalThis.clearTimeout,
      requestAnimationFrame: (callback: FrameRequestCallback) => {
        animationFrames.push(callback);
        return animationFrames.length;
      },
      setTimeout: globalThis.setTimeout,
    },
  });
  try {
    useWorkspaceStateStore.setState({
      currentPageByDocument: {},
    });

    function Harness() {
      documents = useViewerDocuments({ scrollRef: createRef(scroll) });
      return null;
    }

    renderToString(createElement(Harness));

    documents.restoreDocumentPage("doc-1", 4);
    assert.deepEqual(scrollCalls, []);

    documents.handleDocumentPageChange("doc-1", 2);
    assert.deepEqual(scrollCalls, []);
    assert.equal(
      useWorkspaceStateStore.getState().currentPageByDocument["doc-1"],
      4,
    );

    const [attemptRestore] = animationFrames;
    assert.ok(attemptRestore);
    attemptRestore(0);

    assert.deepEqual(scrollCalls, [{ documentId: "doc-1", pageNumber: 4 }]);
    assert.equal(
      useWorkspaceStateStore.getState().currentPageByDocument["doc-1"],
      4,
    );
  } finally {
    if (originalWindowDescriptor) {
      Object.defineProperty(globalThis, "window", originalWindowDescriptor);
    } else {
      delete (globalThis as { window?: Window }).window;
    }
  }
});
