import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, type RefObject } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";
import { act, render } from "@testing-library/react";

import {
  applyViewerActiveDocument,
  applyViewerClosedDocument,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { createRef } from "@/sections/pdf-viewer/test-utils";
import type {
  AnnotationAutosaveCapabilities,
  AnnotationCapability,
  DocumentManagerCapability,
  EmbedPdfDocumentState,
  ExportCapability,
  PluginRegistry,
} from "./embedpdf-capabilities";
import { useViewerDocumentControls } from "./use-viewer-document-controls";
import { useViewerRegistry } from "./use-viewer-registry";

function createDocumentManager(
  overrides: Partial<DocumentManagerCapability> = {},
): DocumentManagerCapability {
  return {
    closeDocument: () => ({ toPromise: async () => undefined }),
    getActiveDocumentId: () => null,
    getDocumentOrder: () => [],
    getOpenDocuments: () => [],
    isDocumentOpen: () => false,
    onActiveDocumentChanged: () => () => {},
    onDocumentClosed: () => () => {},
    onDocumentError: () => () => {},
    onDocumentOpened: () => () => {},
    onDocumentOrderChanged: () => () => {},
    openDocumentBuffer: () => ({ toPromise: async () => undefined }),
    setActiveDocument: () => {},
    ...overrides,
  };
}

function plugin(capability: unknown): { provides: () => unknown } {
  return {
    provides: () => capability,
  };
}

function createRegistry(docManager: DocumentManagerCapability): PluginRegistry {
  return {
    getPlugin: (name) =>
      name === "document-manager" ? plugin(docManager) : null,
  };
}

function openDocumentState(document: EmbedPdfDocumentState): ViewerState {
  return {
    activeDocumentId: document.id,
    openDocumentIds: [document.id],
    documents: {
      [document.id]: createProjectViewerDocumentSnapshot(document),
    },
  };
}

function renderDocumentCloseHarness({
  bufferCacheRef = createRef(new Map<string, ArrayBuffer>()),
  docManager,
  initialViewerState,
}: {
  bufferCacheRef?: RefObject<Map<string, ArrayBuffer>>;
  docManager: DocumentManagerCapability;
  initialViewerState: ViewerState;
}) {
  let viewerState = initialViewerState;
  const viewerStateRef = createRef(viewerState);
  const viewerDocumentsRef = createRef(viewerState.documents);
  const docManagerRef = createRef<DocumentManagerCapability | null>(null);
  const syncViewerRefs = () => {
    viewerStateRef.current = viewerState;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const commitViewerState = (next: ViewerState) => {
    viewerState = next;
    syncViewerRefs();
  };
  let registryControls!: ReturnType<typeof useViewerRegistry>;
  let documentControls!: ReturnType<typeof useViewerDocumentControls>;

  function Harness() {
    registryControls = useViewerRegistry({
      annotationAutosaveRef: createRef<AnnotationAutosaveCapabilities | null>(
        null,
      ),
      annotationRef: createRef<AnnotationCapability | null>(null),
      docManagerRef,
      exportRef: createRef<ExportCapability | null>(null),
      handleAnnotationEvent: () => {},
      handleDocumentPageChange: () => {},
      removeClosedViewerDocument: (documentId) => {
        commitViewerState(applyViewerClosedDocument(viewerState, documentId));
      },
      commitAdapterViewerState: commitViewerState,
      restorePendingDocumentPage: () => false,
      scrollRef: createRef<ScrollCapability | null>(null),
      seedDocumentCurrentPage: () => {},
      setIsReady: () => {},
      syncPendingSelection: async () => {},
      upsertAdapterLoadSnapshot: () => {},
      viewerDocumentsRef,
      viewportRef: createRef<ViewportCapability | null>(null),
    });
    documentControls = useViewerDocumentControls({
      bufferCacheRef,
      closeViewerDocument: registryControls.closeViewerDocument,
      docManagerRef,
      refreshViewerStateFromManager:
        registryControls.refreshViewerStateFromManager,
      setAdapterActiveDocument: (documentId) => {
        commitViewerState(applyViewerActiveDocument(viewerState, documentId));
      },
      viewerStateRef,
    });
    return null;
  }

  render(createElement(Harness));
  act(() => {
    registryControls.onViewerReady(createRegistry(docManager));
  });

  return {
    documentControls,
    getViewerState: () => viewerState,
  };
}

test("manual close removes the viewer document and cached buffer", async () => {
  const documentId = "backend-doc";
  const otherDocumentId = "other-backend-doc";
  const bufferCacheRef = createRef(
    new Map<string, ArrayBuffer>([[documentId, new ArrayBuffer(3)]]),
  );
  let open = true;
  const initialViewerState: ViewerState = {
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
  };
  const docManager = createDocumentManager({
    closeDocument: (closedDocumentId) => ({
      toPromise: async () => {
        assert.equal(closedDocumentId, documentId);
        open = false;
      },
    }),
    getActiveDocumentId: () => (open ? documentId : otherDocumentId),
    getDocumentOrder: () =>
      open ? [documentId, otherDocumentId] : [otherDocumentId],
    getOpenDocuments: () =>
      open
        ? [
            {
              id: documentId,
              name: "Backend.pdf",
              status: "loaded",
              error: null,
            },
            {
              id: otherDocumentId,
              name: "Other.pdf",
              status: "loaded",
              error: null,
            },
          ]
        : [
            {
              id: otherDocumentId,
              name: "Other.pdf",
              status: "loaded",
              error: null,
            },
          ],
    isDocumentOpen: (candidateId) =>
      open
        ? candidateId === documentId || candidateId === otherDocumentId
        : candidateId === otherDocumentId,
  });
  const { documentControls, getViewerState } = renderDocumentCloseHarness({
    bufferCacheRef,
    docManager,
    initialViewerState,
  });

  await act(async () => {
    await documentControls.closeDocument(documentId);
  });

  assert.equal(bufferCacheRef.current.has(documentId), false);
  assert.deepEqual(getViewerState().openDocumentIds, [otherDocumentId]);
  assert.equal(getViewerState().activeDocumentId, otherDocumentId);
  assert.equal(getViewerState().documents[documentId], undefined);
});

test("manual close stays UI-safe when manager sync throws", async (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  const documentId = "backend-doc";
  let open = true;
  const initialViewerState = openDocumentState({
    id: documentId,
    name: "Backend.pdf",
    status: "loaded",
    error: null,
  });
  const docManager = createDocumentManager({
    closeDocument: () => ({
      toPromise: async () => {
        open = false;
      },
    }),
    getOpenDocuments: () => {
      if (!open) {
        throw new Error("Manager sync failed");
      }
      return [
        {
          id: documentId,
          name: "Backend.pdf",
          status: "loaded",
          error: null,
        },
      ];
    },
    isDocumentOpen: (candidateId) => open && candidateId === documentId,
  });
  const { documentControls } = renderDocumentCloseHarness({
    docManager,
    initialViewerState,
  });

  await act(async () => {
    await assert.doesNotReject(() =>
      documentControls.closeDocument(documentId),
    );
  });

  assert.ok(consoleError.mock.callCount() >= 1);
});
