import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { render, waitFor } from "@testing-library/react";

import {
  createPendingSelection,
  type PendingSelection,
} from "@/lib/chat/scope";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { usePendingSelectionDocumentCleanup } from "./use-pending-selection-document-cleanup";

function renderPendingSelectionCleanupHarness({
  localUploadBackendDocumentIds = {},
  pendingSelection,
  viewerState,
}: {
  localUploadBackendDocumentIds?: Record<string, string>;
  pendingSelection: PendingSelection | null;
  viewerState: ViewerState;
}) {
  let cleared = false;

  function Harness({ nextViewerState }: { nextViewerState: ViewerState }) {
    usePendingSelectionDocumentCleanup({
      clearPendingSelection: () => {
        cleared = true;
      },
      pendingSelection,
      viewerIdentity: createViewerIdentityTestResolver({
        getLocalUploadBackendDocumentIds: () => localUploadBackendDocumentIds,
        getViewerState: () => nextViewerState,
      }),
      viewerState: nextViewerState,
    });
    return null;
  }

  const view = render(createElement(Harness, { nextViewerState: viewerState }));
  return {
    isCleared: () => cleared,
    rerender: (nextViewerState: ViewerState) => {
      view.rerender(createElement(Harness, { nextViewerState }));
    },
  };
}

test("closed backend document clears matching pending selection", async () => {
  const documentId = "backend-doc";
  const pendingSelection = createPendingSelection({
    identity: {
      type: "backend",
      backendDocumentId: documentId,
      viewerDocumentId: documentId,
    },
    pages: [{ page_index: 0, rects: [{ x0: 0, x1: 1, y0: 0, y1: 1 }] }],
    text: "Selected text",
  });
  const openViewerState: ViewerState = {
    activeDocumentId: documentId,
    openDocumentIds: [documentId],
    documents: {
      [documentId]: createProjectViewerDocumentSnapshot({
        id: documentId,
        name: "Backend.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
  const harness = renderPendingSelectionCleanupHarness({
    pendingSelection,
    viewerState: openViewerState,
  });

  harness.rerender({
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {},
  });

  await waitFor(() => assert.equal(harness.isCleared(), true));
});

test("closed backend document preserves pending selection for another open document", async () => {
  const documentId = "backend-doc";
  const otherDocumentId = "other-backend-doc";
  const pendingSelection = createPendingSelection({
    identity: {
      type: "backend",
      backendDocumentId: otherDocumentId,
      viewerDocumentId: otherDocumentId,
    },
    pages: [{ page_index: 0, rects: [{ x0: 0, x1: 1, y0: 0, y1: 1 }] }],
    text: "Other selected text",
  });
  const harness = renderPendingSelectionCleanupHarness({
    pendingSelection,
    viewerState: {
      activeDocumentId: documentId,
      openDocumentIds: [documentId, otherDocumentId],
      documents: {
        [documentId]: createProjectViewerDocumentSnapshot({
          id: documentId,
          name: "Backend.pdf",
          status: "loaded",
          error: null,
        }),
        [otherDocumentId]: createProjectViewerDocumentSnapshot({
          id: otherDocumentId,
          name: "Other.pdf",
          status: "loaded",
          error: null,
        }),
      },
    },
  });

  harness.rerender({
    activeDocumentId: otherDocumentId,
    openDocumentIds: [otherDocumentId],
    documents: {
      [otherDocumentId]: createProjectViewerDocumentSnapshot({
        id: otherDocumentId,
        name: "Other.pdf",
        status: "loaded",
        error: null,
      }),
    },
  });

  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(harness.isCleared(), false);
});

test("closed synced local preview clears pending selection by backend identity", async () => {
  const viewerDocumentId = "local-viewer-doc";
  const backendDocumentId = "backend-doc";
  const pendingSelection = createPendingSelection({
    identity: {
      type: "backend",
      backendDocumentId,
      viewerDocumentId: "previous-viewer-doc",
    },
    pages: [{ page_index: 0, rects: [{ x0: 0, x1: 1, y0: 0, y1: 1 }] }],
    text: "Selected text",
  });
  const harness = renderPendingSelectionCleanupHarness({
    localUploadBackendDocumentIds: {
      [viewerDocumentId]: backendDocumentId,
    },
    pendingSelection,
    viewerState: {
      activeDocumentId: viewerDocumentId,
      openDocumentIds: [viewerDocumentId],
      documents: {
        [viewerDocumentId]: createLocalUploadViewerDocumentSnapshot({
          viewerId: viewerDocumentId,
          name: "Local.pdf",
          status: "loaded",
          error: null,
        }),
      },
    },
  });

  harness.rerender({
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {},
  });

  await waitFor(() => assert.equal(harness.isCleared(), true));
});
