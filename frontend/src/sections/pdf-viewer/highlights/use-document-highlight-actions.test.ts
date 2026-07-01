import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { renderToString } from "react-dom/server";
import { toast, type ToastT } from "sonner";

import {
  applyViewerActiveDocument,
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { PdfAdapterUserVisibleError } from "@/sections/pdf-viewer/adapter/pdf-adapter-errors";
import type { CitationHighlightAdapterPort } from "@/sections/pdf-viewer/adapter/types";
import type { ClearDocumentHighlightsTarget } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { useDocumentHighlightActions } from "./use-document-highlight-actions";

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

test("citation highlighting stops after explicit backend open failure", async () => {
  const toastCount = toast.getToasts().length;
  const activatedDocumentIds: string[] = [];
  const clearedTargets: ClearDocumentHighlightsTarget[] = [];
  const scrolledDocumentIds: string[] = [];
  const annotatedDocumentIds: string[] = [];
  const highlightedDocumentIds: string[] = [];
  const adapter: CitationHighlightAdapterPort = {
    activateViewerDocument: (documentId) => {
      activatedDocumentIds.push(documentId);
      return true;
    },
    createAnnotation: (documentId) => {
      annotatedDocumentIds.push(documentId);
      return true;
    },
    isViewerDocumentAvailable: () => true,
    scrollToPage: (documentId) => {
      scrolledDocumentIds.push(documentId);
    },
  };
  let controls!: ReturnType<typeof useDocumentHighlightActions>;

  function Harness() {
    controls = useDocumentHighlightActions({
      adapter,
      clearDocumentHighlights: (target) => {
        clearedTargets.push(target);
      },
      ensureBackendDocumentOpen: async () => {
        throw new PdfAdapterUserVisibleError(
          "Failed to open PDF",
          "PDF unavailable",
        );
      },
      viewerIdentity: createViewerIdentityTestResolver({
        getViewerState: () => ({
          activeDocumentId: null,
          openDocumentIds: [],
          documents: {},
        }),
      }),
      setDocumentHighlightRefs: (documentId) => {
        highlightedDocumentIds.push(documentId);
      },
    });
    return null;
  }

  renderToString(createElement(Harness));

  await controls.highlightBackendDocumentRegions("backend-doc", [
    { page_index: 0, bbox_2d: [1, 2, 3, 4] },
  ]);

  assert.deepEqual(activatedDocumentIds, []);
  assert.deepEqual(clearedTargets, []);
  assert.deepEqual(scrolledDocumentIds, []);
  assert.deepEqual(annotatedDocumentIds, []);
  assert.deepEqual(highlightedDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Failed to open PDF");
  assert.equal(toastEntry.description, "PDF unavailable");
});

test("citation highlights use an open synced local viewer document for a backend id", async () => {
  const activatedDocumentIds: string[] = [];
  const clearedTargets: ClearDocumentHighlightsTarget[] = [];
  const scrolledDocumentIds: string[] = [];
  let viewerState: ViewerState = {
    activeDocumentId: null,
    openDocumentIds: ["viewer-temp"],
    documents: {
      "viewer-temp": createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-temp",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
  const adapter: CitationHighlightAdapterPort = {
    activateViewerDocument: (documentId) => {
      activatedDocumentIds.push(documentId);
      viewerState = applyViewerActiveDocument(viewerState, documentId);
      return true;
    },
    createAnnotation: () => false,
    isViewerDocumentAvailable: (documentId) => documentId === "viewer-temp",
    scrollToPage: (documentId) => {
      scrolledDocumentIds.push(documentId);
    },
  };
  let controls!: ReturnType<typeof useDocumentHighlightActions>;

  function Harness() {
    controls = useDocumentHighlightActions({
      adapter,
      clearDocumentHighlights: (target) => {
        clearedTargets.push(target);
      },
      ensureBackendDocumentOpen: async () => undefined,
      viewerIdentity: createViewerIdentityTestResolver({
        getLocalUploadBackendDocumentIds: () => ({
          "viewer-temp": "backend-doc",
        }),
        getViewerState: () => viewerState,
      }),
      setDocumentHighlightRefs: () => {},
    });
    return null;
  }

  renderToString(createElement(Harness));

  await controls.highlightBackendDocumentRegions("backend-doc", [], {
    pageIndices: [2],
  });

  assert.deepEqual(activatedDocumentIds, ["viewer-temp"]);
  assert.deepEqual(clearedTargets, [
    { type: "viewer", viewerDocumentId: "viewer-temp" },
  ]);
  assert.equal(viewerState.activeDocumentId, "viewer-temp");
  assert.deepEqual(scrolledDocumentIds, ["viewer-temp"]);
});

test("citation highlights open closed backend documents before applying visible highlight state", async () => {
  const activatedDocumentIds: string[] = [];
  const clearedTargets: ClearDocumentHighlightsTarget[] = [];
  const scrolledDocumentIds: string[] = [];
  let viewerState: ViewerState = {
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {},
  };
  const adapter: CitationHighlightAdapterPort = {
    activateViewerDocument: (documentId) => {
      activatedDocumentIds.push(documentId);
      viewerState = applyViewerActiveDocument(viewerState, documentId);
      return true;
    },
    createAnnotation: () => false,
    isViewerDocumentAvailable: (documentId) =>
      viewerState.openDocumentIds.includes(documentId),
    scrollToPage: (documentId) => {
      scrolledDocumentIds.push(documentId);
    },
  };
  let openCalls = 0;
  let controls!: ReturnType<typeof useDocumentHighlightActions>;

  function Harness() {
    controls = useDocumentHighlightActions({
      adapter,
      clearDocumentHighlights: (target) => {
        clearedTargets.push(target);
      },
      ensureBackendDocumentOpen: async (backendDocumentId) => {
        openCalls += 1;
        viewerState = {
          activeDocumentId: null,
          openDocumentIds: [backendDocumentId],
          documents: {
            [backendDocumentId]: createProjectViewerDocumentSnapshot({
              id: backendDocumentId,
              name: "Backend.pdf",
              status: "loaded",
              error: null,
            }),
          },
        };
      },
      viewerIdentity: createViewerIdentityTestResolver({
        getViewerState: () => viewerState,
      }),
      setDocumentHighlightRefs: () => {},
    });
    return null;
  }

  renderToString(createElement(Harness));

  await controls.highlightBackendDocumentRegions("backend-doc", [], {
    pageIndices: [1],
  });

  assert.equal(openCalls, 1);
  assert.deepEqual(activatedDocumentIds, ["backend-doc"]);
  assert.deepEqual(clearedTargets, [
    { type: "viewer", viewerDocumentId: "backend-doc" },
  ]);
  assert.equal(viewerState.activeDocumentId, "backend-doc");
  assert.deepEqual(scrolledDocumentIds, ["backend-doc"]);
});
