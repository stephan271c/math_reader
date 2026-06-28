import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, type RefObject } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";
import { renderToString } from "react-dom/server";

import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import type {
  AnnotationAutosaveCapabilities,
  AnnotationCapability,
  DocumentManagerCapability,
  EmbedPdfDocumentState,
  ExportCapability,
  PluginRegistry,
} from "./pdf-viewer/embedpdf-capabilities";
import type { ClearDocumentHighlightsTarget } from "./pdf-viewer/types";
import { useViewerDocumentControls } from "./pdf-viewer/use-viewer-document-controls";
import { useViewerRegistry } from "./pdf-viewer/use-viewer-registry";
import { createRef } from "./pdf-viewer-test-utils";

type ClosedDocumentListener = Parameters<
  DocumentManagerCapability["onDocumentClosed"]
>[0];
type OpenedDocumentListener = Parameters<
  DocumentManagerCapability["onDocumentOpened"]
>[0];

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

function createRegistry(
  plugins: Record<string, { provides?: () => unknown } | null>,
): PluginRegistry {
  return {
    getPlugin: (name) => plugins[name],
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

function renderCloseHarness({
  bufferCacheRef,
  clearAnnotationAutosaveState,
  clearDocumentHighlights,
  clearDocumentPageRestoreRuntime,
  docManager,
  initialViewerState,
  syncFromManagerOverride,
}: {
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  clearAnnotationAutosaveState: (documentId: string) => void;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  clearDocumentPageRestoreRuntime: (documentId: string) => void;
  docManager: DocumentManagerCapability;
  initialViewerState: ViewerState;
  syncFromManagerOverride?: () => void;
}) {
  const viewerStateRef = createRef(initialViewerState);
  const viewerDocumentsRef = createRef(initialViewerState.documents);
  const docManagerRef = createRef<DocumentManagerCapability | null>(null);
  const registry = createRegistry({
    "document-manager": plugin(docManager),
  });
  let registryControls!: ReturnType<typeof useViewerRegistry>;
  let documentControls!: ReturnType<typeof useViewerDocumentControls>;

  const syncViewerStoreRefs = () => {
    const viewerState = useWorkspaceStateStore.getState().viewerState;
    viewerStateRef.current = viewerState;
    viewerDocumentsRef.current = viewerState.documents;
  };

  function Harness() {
    registryControls = useViewerRegistry({
      annotationAutosaveRef: createRef<AnnotationAutosaveCapabilities | null>(
        null,
      ),
      annotationRef: createRef<AnnotationCapability | null>(null),
      clearAnnotationAutosaveState,
      clearDocumentPageRestoreRuntime,
      clearDocumentHighlights,
      docManagerRef,
      exportRef: createRef<ExportCapability | null>(null),
      handleDocumentPageChange: () => {},
      hydratedProjectRef: createRef<string | null>(null),
      projectId: "project-1",
      restorePendingDocumentPage: () => false,
      scheduleAnnotationAutosave: () => {},
      scrollRef: createRef<ScrollCapability | null>(null),
      seedDocumentCurrentPage: () => {},
      selectedDocumentIdsLengthRef: createRef(0),
      setIsReady: () => {},
      setSelectedDocumentIds: () => {},
      syncPendingSelection: async () => {},
      syncViewerStoreRefs,
      viewerDocumentsRef,
      viewportRef: createRef<ViewportCapability | null>(null),
    });
    documentControls = useViewerDocumentControls({
      bufferCacheRef,
      closeViewerDocument: registryControls.closeViewerDocument,
      docManagerRef,
      syncFromManager:
        syncFromManagerOverride ?? registryControls.syncFromManager,
      syncViewerStoreRefs,
      viewerStateRef,
    });
    return null;
  }

  renderToString(createElement(Harness));
  registryControls.onViewerReady(registry);

  return {
    documentControls,
    syncViewerStoreRefs,
  };
}

test("manual close removes viewer state and clears transient document state", async () => {
  const documentId = "backend-doc";
  const bufferCacheRef = createRef(
    new Map<string, ArrayBuffer>([[documentId, new ArrayBuffer(3)]]),
  );
  const clearedHighlights: ClearDocumentHighlightsTarget[] = [];
  const clearedAutosave: string[] = [];
  const clearedPageRuntime: string[] = [];
  let open = true;
  const listeners: { closed?: ClosedDocumentListener } = {};
  const initialViewerState = openDocumentState({
    id: documentId,
    name: "Backend.pdf",
    status: "loaded",
    error: null,
  });
  const docManager = createDocumentManager({
    closeDocument: (closedDocumentId) => ({
      toPromise: async () => {
        assert.equal(closedDocumentId, documentId);
        open = false;
        assert.ok(listeners.closed);
        listeners.closed(closedDocumentId);
      },
    }),
    getActiveDocumentId: () => (open ? documentId : null),
    getDocumentOrder: () => (open ? [documentId] : []),
    getOpenDocuments: () =>
      open
        ? [
            {
              id: documentId,
              name: "Backend.pdf",
              status: "loaded",
              error: null,
            },
          ]
        : [],
    isDocumentOpen: (candidateId) => open && candidateId === documentId,
    onDocumentClosed: (listener) => {
      listeners.closed = listener;
      return () => {};
    },
  });
  useWorkspaceStateStore.setState({
    viewerState: initialViewerState,
    currentPageByDocument: { [documentId]: 7 },
    projects: {
      "project-1": {
        openDocumentIds: [documentId],
        activeDocumentId: documentId,
        pageByDocumentId: { [documentId]: 7 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
    },
  });
  const { documentControls } = renderCloseHarness({
    bufferCacheRef,
    clearAnnotationAutosaveState: (closedDocumentId) => {
      clearedAutosave.push(closedDocumentId);
    },
    clearDocumentHighlights: (target) => {
      clearedHighlights.push(target);
    },
    clearDocumentPageRestoreRuntime: (closedDocumentId) => {
      clearedPageRuntime.push(closedDocumentId);
    },
    docManager,
    initialViewerState,
  });

  await documentControls.closeDocument(documentId);

  const state = useWorkspaceStateStore.getState();
  assert.equal(bufferCacheRef.current.has(documentId), false);
  assert.deepEqual(clearedHighlights, [
    { type: "viewer", viewerDocumentId: documentId },
  ]);
  assert.deepEqual(clearedAutosave, [documentId]);
  assert.deepEqual(clearedPageRuntime, [documentId]);
  assert.deepEqual(state.viewerState.openDocumentIds, []);
  assert.equal(state.viewerState.documents[documentId], undefined);
  assert.equal(state.currentPageByDocument[documentId], undefined);
  assert.equal(state.projects["project-1"], undefined);
});

test("manual close performs the same observable cleanup when the adapter omits a close event", async () => {
  const documentId = "backend-doc";
  const bufferCacheRef = createRef(
    new Map<string, ArrayBuffer>([[documentId, new ArrayBuffer(3)]]),
  );
  const clearedHighlights: ClearDocumentHighlightsTarget[] = [];
  const clearedAutosave: string[] = [];
  const clearedPageRuntime: string[] = [];
  let open = true;
  const initialViewerState = openDocumentState({
    id: documentId,
    name: "Backend.pdf",
    status: "loaded",
    error: null,
  });
  const docManager = createDocumentManager({
    closeDocument: (closedDocumentId) => ({
      toPromise: async () => {
        assert.equal(closedDocumentId, documentId);
        open = false;
      },
    }),
    getActiveDocumentId: () => (open ? documentId : null),
    getDocumentOrder: () => (open ? [documentId] : []),
    getOpenDocuments: () =>
      open
        ? [
            {
              id: documentId,
              name: "Backend.pdf",
              status: "loaded",
              error: null,
            },
          ]
        : [],
    isDocumentOpen: (candidateId) => open && candidateId === documentId,
  });
  useWorkspaceStateStore.setState({
    viewerState: initialViewerState,
    currentPageByDocument: { [documentId]: 5 },
    projects: {
      "project-1": {
        openDocumentIds: [documentId],
        activeDocumentId: documentId,
        pageByDocumentId: { [documentId]: 5 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
    },
  });
  const { documentControls } = renderCloseHarness({
    bufferCacheRef,
    clearAnnotationAutosaveState: (closedDocumentId) => {
      clearedAutosave.push(closedDocumentId);
    },
    clearDocumentHighlights: (target) => {
      clearedHighlights.push(target);
    },
    clearDocumentPageRestoreRuntime: (closedDocumentId) => {
      clearedPageRuntime.push(closedDocumentId);
    },
    docManager,
    initialViewerState,
  });

  await documentControls.closeDocument(documentId);

  const state = useWorkspaceStateStore.getState();
  assert.equal(bufferCacheRef.current.has(documentId), false);
  assert.deepEqual(clearedHighlights, [
    { type: "viewer", viewerDocumentId: documentId },
  ]);
  assert.deepEqual(clearedAutosave, [documentId]);
  assert.deepEqual(clearedPageRuntime, [documentId]);
  assert.deepEqual(state.viewerState.openDocumentIds, []);
  assert.equal(state.viewerState.documents[documentId], undefined);
  assert.equal(state.currentPageByDocument[documentId], undefined);
  assert.equal(state.projects["project-1"], undefined);
});

test("manual close cleanup remains idempotent when the adapter emits a delayed close event", async () => {
  const documentId = "backend-doc";
  const bufferCacheRef = createRef(
    new Map<string, ArrayBuffer>([[documentId, new ArrayBuffer(3)]]),
  );
  const clearedHighlights: ClearDocumentHighlightsTarget[] = [];
  const clearedAutosave: string[] = [];
  const clearedPageRuntime: string[] = [];
  let open = true;
  const listeners: { closed?: ClosedDocumentListener } = {};
  const initialViewerState = openDocumentState({
    id: documentId,
    name: "Backend.pdf",
    status: "loaded",
    error: null,
  });
  const docManager = createDocumentManager({
    closeDocument: (closedDocumentId) => ({
      toPromise: async () => {
        assert.equal(closedDocumentId, documentId);
        open = false;
      },
    }),
    getActiveDocumentId: () => (open ? documentId : null),
    getDocumentOrder: () => (open ? [documentId] : []),
    getOpenDocuments: () =>
      open
        ? [
            {
              id: documentId,
              name: "Backend.pdf",
              status: "loaded",
              error: null,
            },
          ]
        : [],
    isDocumentOpen: (candidateId) => open && candidateId === documentId,
    onDocumentClosed: (listener) => {
      listeners.closed = listener;
      return () => {};
    },
  });
  useWorkspaceStateStore.setState({
    viewerState: initialViewerState,
    currentPageByDocument: { [documentId]: 5 },
    projects: {
      "project-1": {
        openDocumentIds: [documentId],
        activeDocumentId: documentId,
        pageByDocumentId: { [documentId]: 5 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
    },
  });
  const { documentControls } = renderCloseHarness({
    bufferCacheRef,
    clearAnnotationAutosaveState: (closedDocumentId) => {
      clearedAutosave.push(closedDocumentId);
    },
    clearDocumentHighlights: (target) => {
      clearedHighlights.push(target);
    },
    clearDocumentPageRestoreRuntime: (closedDocumentId) => {
      clearedPageRuntime.push(closedDocumentId);
    },
    docManager,
    initialViewerState,
  });

  await documentControls.closeDocument(documentId);
  assert.ok(listeners.closed);
  listeners.closed(documentId);

  assert.deepEqual(clearedHighlights, [
    { type: "viewer", viewerDocumentId: documentId },
  ]);
  assert.deepEqual(clearedAutosave, [documentId]);
  assert.deepEqual(clearedPageRuntime, [documentId]);
  assert.equal(bufferCacheRef.current.has(documentId), false);
});

test("delayed close events do not clean up a same-id document reopened after fallback cleanup", async () => {
  const documentId = "backend-doc";
  const bufferCacheRef = createRef(
    new Map<string, ArrayBuffer>([[documentId, new ArrayBuffer(3)]]),
  );
  const clearedHighlights: ClearDocumentHighlightsTarget[] = [];
  const clearedAutosave: string[] = [];
  const clearedPageRuntime: string[] = [];
  let open = true;
  const listeners: {
    closed?: ClosedDocumentListener;
    opened?: OpenedDocumentListener;
  } = {};
  const initialViewerState = openDocumentState({
    id: documentId,
    name: "Backend.pdf",
    status: "loaded",
    error: null,
  });
  const docManager = createDocumentManager({
    closeDocument: (closedDocumentId) => ({
      toPromise: async () => {
        assert.equal(closedDocumentId, documentId);
        open = false;
      },
    }),
    getActiveDocumentId: () => (open ? documentId : null),
    getDocumentOrder: () => (open ? [documentId] : []),
    getOpenDocuments: () =>
      open
        ? [
            {
              id: documentId,
              name: "Reopened.pdf",
              status: "loaded",
              error: null,
            },
          ]
        : [],
    isDocumentOpen: (candidateId) => open && candidateId === documentId,
    onDocumentClosed: (listener) => {
      listeners.closed = listener;
      return () => {};
    },
    onDocumentOpened: (listener) => {
      listeners.opened = listener;
      return () => {};
    },
  });
  useWorkspaceStateStore.setState({
    viewerState: initialViewerState,
    currentPageByDocument: { [documentId]: 5 },
    projects: {
      "project-1": {
        openDocumentIds: [documentId],
        activeDocumentId: documentId,
        pageByDocumentId: { [documentId]: 5 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
    },
  });
  const { documentControls } = renderCloseHarness({
    bufferCacheRef,
    clearAnnotationAutosaveState: (closedDocumentId) => {
      clearedAutosave.push(closedDocumentId);
    },
    clearDocumentHighlights: (target) => {
      clearedHighlights.push(target);
    },
    clearDocumentPageRestoreRuntime: (closedDocumentId) => {
      clearedPageRuntime.push(closedDocumentId);
    },
    docManager,
    initialViewerState,
  });

  await documentControls.closeDocument(documentId);
  open = true;
  assert.ok(listeners.opened);
  listeners.opened({
    id: documentId,
    name: "Reopened.pdf",
    status: "loaded",
    error: null,
  });
  assert.ok(listeners.closed);
  listeners.closed(documentId);

  assert.deepEqual(clearedHighlights, [
    { type: "viewer", viewerDocumentId: documentId },
  ]);
  assert.deepEqual(clearedAutosave, [documentId]);
  assert.deepEqual(clearedPageRuntime, [documentId]);
  assert.deepEqual(
    useWorkspaceStateStore.getState().viewerState.openDocumentIds,
    [documentId],
  );
  assert.equal(
    useWorkspaceStateStore.getState().viewerState.documents[documentId]?.name,
    "Reopened.pdf",
  );
});

test("close cleanup uses the pre-close backend identity for synced local uploads", async () => {
  const viewerDocumentId = "local-viewer-doc";
  const backendDocumentId = "backend-doc";
  const bufferCacheRef = createRef(
    new Map<string, ArrayBuffer>([[viewerDocumentId, new ArrayBuffer(3)]]),
  );
  const initialViewerState: ViewerState = {
    activeDocumentId: viewerDocumentId,
    openDocumentIds: [viewerDocumentId],
    documents: {
      [viewerDocumentId]: createLocalUploadViewerDocumentSnapshot({
        viewerId: viewerDocumentId,
        name: "Local.pdf",
        status: "loaded",
        error: null,
        upload: {
          status: "synced",
          backendDocumentId,
        },
      }),
    },
  };
  let open = true;
  const docManager = createDocumentManager({
    closeDocument: (documentId) => ({
      toPromise: async () => {
        assert.equal(documentId, viewerDocumentId);
        open = false;
        useWorkspaceStateStore.getState().replaceViewerSnapshotFromAdapter({
          activeDocumentId: null,
          openDocumentIds: [],
          documents: {},
        });
      },
    }),
    getActiveDocumentId: () => (open ? viewerDocumentId : null),
    getDocumentOrder: () => (open ? [viewerDocumentId] : []),
    getOpenDocuments: () =>
      open
        ? [
            {
              id: viewerDocumentId,
              name: "Local.pdf",
              status: "loaded",
              error: null,
            },
          ]
        : [],
    isDocumentOpen: (documentId) => open && documentId === viewerDocumentId,
  });
  useWorkspaceStateStore.setState({
    viewerState: initialViewerState,
    currentPageByDocument: { [viewerDocumentId]: 8 },
    projects: {
      "project-1": {
        openDocumentIds: [backendDocumentId],
        activeDocumentId: backendDocumentId,
        pageByDocumentId: { [backendDocumentId]: 8 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
    },
  });
  const { documentControls, syncViewerStoreRefs } = renderCloseHarness({
    bufferCacheRef,
    clearAnnotationAutosaveState: () => {},
    clearDocumentHighlights: () => {},
    clearDocumentPageRestoreRuntime: () => {},
    docManager,
    initialViewerState,
  });
  syncViewerStoreRefs();

  await documentControls.closeDocument(viewerDocumentId);

  const state = useWorkspaceStateStore.getState();
  assert.equal(bufferCacheRef.current.has(viewerDocumentId), false);
  assert.deepEqual(state.viewerState.openDocumentIds, []);
  assert.deepEqual(state.viewerState.documents, {});
  assert.equal(state.currentPageByDocument[viewerDocumentId], undefined);
  assert.equal(state.projects["project-1"], undefined);
});

test("missing close-event cleanup stays UI-safe when manager sync throws", async (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  const documentId = "backend-doc";
  const bufferCacheRef = createRef(
    new Map<string, ArrayBuffer>([[documentId, new ArrayBuffer(3)]]),
  );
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
  useWorkspaceStateStore.setState({
    viewerState: initialViewerState,
    currentPageByDocument: { [documentId]: 3 },
  });
  const { documentControls } = renderCloseHarness({
    bufferCacheRef,
    clearAnnotationAutosaveState: () => {},
    clearDocumentHighlights: () => {},
    clearDocumentPageRestoreRuntime: () => {},
    docManager,
    initialViewerState,
  });

  await assert.doesNotReject(() => documentControls.closeDocument(documentId));

  assert.equal(bufferCacheRef.current.has(documentId), false);
  assert.equal(consoleError.mock.callCount(), 1);
});
