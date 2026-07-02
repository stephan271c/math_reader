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
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { TRANSIENT_HIGHLIGHT_CONTENTS } from "./transient-highlights";
import { useDocumentHighlightActions } from "./use-document-highlight-actions";

interface ReplaceCall {
  contents: string;
  regionCount: number;
  viewerDocumentId: string;
}

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

test("citation highlighting stops after explicit backend open failure", async () => {
  const toastCount = toast.getToasts().length;
  const activatedDocumentIds: string[] = [];
  const replaceCalls: ReplaceCall[] = [];
  const scrolledDocumentIds: string[] = [];
  const adapter: CitationHighlightAdapterPort = {
    activateViewerDocument: (documentId) => {
      activatedDocumentIds.push(documentId);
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
      replaceDocumentHighlights: (viewerDocumentId, regions, options) => {
        replaceCalls.push({
          contents: options.contents,
          regionCount: regions.length,
          viewerDocumentId,
        });
        return true;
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
    });
    return null;
  }

  renderToString(createElement(Harness));

  const highlighted = await controls.highlightBackendDocumentRegions(
    "backend-doc",
    [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
  );

  assert.equal(highlighted, false);
  assert.deepEqual(activatedDocumentIds, []);
  assert.deepEqual(replaceCalls, []);
  assert.deepEqual(scrolledDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Failed to open PDF");
  assert.equal(toastEntry.description, "PDF unavailable");
});

test("citation highlighting returns false when viewer activation is refused", async () => {
  const toastCount = toast.getToasts().length;
  const documentId = "backend-doc";
  const activatedDocumentIds: string[] = [];
  const replaceCalls: ReplaceCall[] = [];
  const scrolledDocumentIds: string[] = [];
  const adapter: CitationHighlightAdapterPort = {
    activateViewerDocument: (viewerDocumentId) => {
      activatedDocumentIds.push(viewerDocumentId);
      return false;
    },
    isViewerDocumentAvailable: (viewerDocumentId) =>
      viewerDocumentId === documentId,
    scrollToPage: (viewerDocumentId) => {
      scrolledDocumentIds.push(viewerDocumentId);
    },
  };
  let controls!: ReturnType<typeof useDocumentHighlightActions>;

  function Harness() {
    controls = useDocumentHighlightActions({
      adapter,
      replaceDocumentHighlights: (viewerDocumentId, regions, options) => {
        replaceCalls.push({
          contents: options.contents,
          regionCount: regions.length,
          viewerDocumentId,
        });
        return true;
      },
      ensureBackendDocumentOpen: async () => undefined,
      viewerIdentity: createViewerIdentityTestResolver({
        getViewerState: () => ({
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
        }),
      }),
    });
    return null;
  }

  renderToString(createElement(Harness));

  const highlighted = await controls.highlightBackendDocumentRegions(
    documentId,
    [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
  );

  assert.equal(highlighted, false);
  assert.deepEqual(activatedDocumentIds, [documentId]);
  assert.deepEqual(replaceCalls, []);
  assert.deepEqual(scrolledDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount);
});

test("citation highlights use an open synced local viewer document for a backend id", async () => {
  const activatedDocumentIds: string[] = [];
  const replaceCalls: ReplaceCall[] = [];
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
    isViewerDocumentAvailable: (documentId) => documentId === "viewer-temp",
    scrollToPage: (documentId) => {
      scrolledDocumentIds.push(documentId);
    },
  };
  let controls!: ReturnType<typeof useDocumentHighlightActions>;

  function Harness() {
    controls = useDocumentHighlightActions({
      adapter,
      replaceDocumentHighlights: (viewerDocumentId, regions, options) => {
        replaceCalls.push({
          contents: options.contents,
          regionCount: regions.length,
          viewerDocumentId,
        });
        return true;
      },
      ensureBackendDocumentOpen: async () => undefined,
      viewerIdentity: createViewerIdentityTestResolver({
        getLocalUploadBackendDocumentIds: () => ({
          "viewer-temp": "backend-doc",
        }),
        getViewerState: () => viewerState,
      }),
    });
    return null;
  }

  renderToString(createElement(Harness));

  const highlighted = await controls.highlightBackendDocumentRegions(
    "backend-doc",
    [],
    {
      pageIndices: [2],
    },
  );

  assert.equal(highlighted, true);
  assert.deepEqual(activatedDocumentIds, ["viewer-temp"]);
  assert.deepEqual(replaceCalls, [
    {
      contents: TRANSIENT_HIGHLIGHT_CONTENTS.citation,
      regionCount: 0,
      viewerDocumentId: "viewer-temp",
    },
  ]);
  assert.equal(viewerState.activeDocumentId, "viewer-temp");
  assert.deepEqual(scrolledDocumentIds, ["viewer-temp"]);
});

test("citation highlights open closed backend documents before applying visible highlight state", async () => {
  const activatedDocumentIds: string[] = [];
  const replaceCalls: ReplaceCall[] = [];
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
      replaceDocumentHighlights: (viewerDocumentId, regions, options) => {
        replaceCalls.push({
          contents: options.contents,
          regionCount: regions.length,
          viewerDocumentId,
        });
        return true;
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
    });
    return null;
  }

  renderToString(createElement(Harness));

  const highlighted = await controls.highlightBackendDocumentRegions(
    "backend-doc",
    [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
    {
      pageIndices: [1],
    },
  );

  assert.equal(highlighted, true);
  assert.equal(openCalls, 1);
  assert.deepEqual(activatedDocumentIds, ["backend-doc"]);
  assert.deepEqual(replaceCalls, [
    {
      contents: TRANSIENT_HIGHLIGHT_CONTENTS.citation,
      regionCount: 1,
      viewerDocumentId: "backend-doc",
    },
  ]);
  assert.equal(viewerState.activeDocumentId, "backend-doc");
  assert.deepEqual(scrolledDocumentIds, ["backend-doc"]);
});

test("citation highlights report owner replace failure without caller-side creates", async () => {
  const toastCount = toast.getToasts().length;
  const documentId = "backend-doc";
  const activatedDocumentIds: string[] = [];
  const replaceCalls: ReplaceCall[] = [];
  const scrolledDocumentIds: string[] = [];
  const adapter: CitationHighlightAdapterPort = {
    activateViewerDocument: (viewerDocumentId) => {
      activatedDocumentIds.push(viewerDocumentId);
      return true;
    },
    isViewerDocumentAvailable: (viewerDocumentId) =>
      viewerDocumentId === documentId,
    scrollToPage: (viewerDocumentId) => {
      scrolledDocumentIds.push(viewerDocumentId);
    },
  };
  let controls!: ReturnType<typeof useDocumentHighlightActions>;

  function Harness() {
    controls = useDocumentHighlightActions({
      adapter,
      replaceDocumentHighlights: (viewerDocumentId, regions, options) => {
        replaceCalls.push({
          contents: options.contents,
          regionCount: regions.length,
          viewerDocumentId,
        });
        return false;
      },
      ensureBackendDocumentOpen: async () => undefined,
      viewerIdentity: createViewerIdentityTestResolver({
        getViewerState: () => ({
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
        }),
      }),
    });
    return null;
  }

  renderToString(createElement(Harness));

  const highlighted = await controls.highlightBackendDocumentRegions(
    documentId,
    [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
  );

  assert.equal(highlighted, false);
  assert.deepEqual(activatedDocumentIds, [documentId]);
  assert.deepEqual(replaceCalls, [
    {
      contents: TRANSIENT_HIGHLIGHT_CONTENTS.citation,
      regionCount: 1,
      viewerDocumentId: documentId,
    },
  ]);
  assert.deepEqual(scrolledDocumentIds, [documentId]);
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(lastToast().title, "PDF annotations are still initializing.");
});

test("citation highlights surface owner-thrown highlight failure", async () => {
  const toastCount = toast.getToasts().length;
  const documentId = "backend-doc";
  const ownerError = new Error("incoherent highlight state");
  const activatedDocumentIds: string[] = [];
  const replaceCalls: ReplaceCall[] = [];
  const scrolledDocumentIds: string[] = [];
  const adapter: CitationHighlightAdapterPort = {
    activateViewerDocument: (viewerDocumentId) => {
      activatedDocumentIds.push(viewerDocumentId);
      return true;
    },
    isViewerDocumentAvailable: (viewerDocumentId) =>
      viewerDocumentId === documentId,
    scrollToPage: (viewerDocumentId) => {
      scrolledDocumentIds.push(viewerDocumentId);
    },
  };
  let controls!: ReturnType<typeof useDocumentHighlightActions>;

  function Harness() {
    controls = useDocumentHighlightActions({
      adapter,
      replaceDocumentHighlights: (viewerDocumentId, regions, options) => {
        replaceCalls.push({
          contents: options.contents,
          regionCount: regions.length,
          viewerDocumentId,
        });
        throw ownerError;
      },
      ensureBackendDocumentOpen: async () => undefined,
      viewerIdentity: createViewerIdentityTestResolver({
        getViewerState: () => ({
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
        }),
      }),
    });
    return null;
  }

  renderToString(createElement(Harness));

  const highlighted = await controls.highlightBackendDocumentRegions(
    documentId,
    [
      { page_index: 0, bbox_2d: [1, 2, 3, 4] },
      { page_index: 1, bbox_2d: [5, 6, 7, 8] },
    ],
  );

  assert.equal(highlighted, false);
  assert.deepEqual(activatedDocumentIds, [documentId]);
  assert.deepEqual(replaceCalls, [
    {
      contents: TRANSIENT_HIGHLIGHT_CONTENTS.citation,
      regionCount: 2,
      viewerDocumentId: documentId,
    },
  ]);
  assert.deepEqual(scrolledDocumentIds, [documentId]);
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(lastToast().title, "PDF annotations are still initializing.");
  assert.equal(
    lastToast().description,
    "Please try again after the PDF viewer finishes updating.",
  );
});
