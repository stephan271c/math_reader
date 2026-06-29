import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, useEffect, type RefObject } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";
import { act, render, waitFor } from "@testing-library/react";

import {
  createPendingSelection,
  type PendingSelection,
} from "@/lib/chat-scope";
import {
  createViewerDocumentFromLoadSnapshot,
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  upsertViewerDocument,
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
import {
  applyViewerActiveDocument,
  applyViewerClosedDocument,
} from "./pdf-viewer/viewer-runtime-state";
import { useWorkspacePersistence } from "./pdf-viewer/use-workspace-persistence";
import { createRef, documentFixture } from "./pdf-viewer-test-utils";
import { SelectionProvider, useSelection } from "./selection";

type ClosedDocumentListener = Parameters<
  DocumentManagerCapability["onDocumentClosed"]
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
  cancelPendingSelectionRequestForDocument = () => {},
  clearAnnotationAutosaveState,
  clearDocumentHighlights,
  clearDocumentPageRestoreRuntime,
  clearPendingSelectionForDocument,
  docManager,
  initialCurrentPageByDocument = {},
  initialPendingSelection,
  initialViewerState,
  localUploadBackendDocumentIds = {},
  syncFromManagerOverride,
  useProviderPendingSelection = false,
}: {
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  cancelPendingSelectionRequestForDocument?: (identity: {
    backendDocumentId: string | null;
    viewerDocumentId: string;
  }) => void;
  clearAnnotationAutosaveState: (documentId: string) => void;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  clearDocumentPageRestoreRuntime: (documentId: string) => void;
  clearPendingSelectionForDocument?: (identity: {
    backendDocumentId: string | null;
    viewerDocumentId: string;
  }) => void;
  docManager: DocumentManagerCapability;
  initialCurrentPageByDocument?: Record<string, number>;
  initialPendingSelection?: PendingSelection | null;
  initialViewerState: ViewerState;
  localUploadBackendDocumentIds?: Record<string, string>;
  syncFromManagerOverride?: () => void;
  useProviderPendingSelection?: boolean;
}) {
  let viewerState = initialViewerState;
  let currentPageByDocument = initialCurrentPageByDocument;
  let pendingSelection: PendingSelection | null = null;
  let seededPendingSelection = false;
  const viewerStateRef = createRef(viewerState);
  const viewerDocumentsRef = createRef(viewerState.documents);
  const docManagerRef = createRef<DocumentManagerCapability | null>(null);
  const registry = createRegistry({
    "document-manager": plugin(docManager),
  });
  let registryControls!: ReturnType<typeof useViewerRegistry>;
  let documentControls!: ReturnType<typeof useViewerDocumentControls>;

  const syncViewerRefs = () => {
    viewerStateRef.current = viewerState;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const commitViewerState = (next: ViewerState) => {
    viewerState = next;
    syncViewerRefs();
  };
  const commitCurrentPageByDocument = (next: Record<string, number>) => {
    currentPageByDocument = next;
  };

  function Harness() {
    const {
      clearPendingSelectionForDocument:
        clearProviderPendingSelectionForDocument,
      pendingSelection: providerPendingSelection,
      setPendingSelection,
    } = useSelection();

    useEffect(() => {
      if (initialPendingSelection === undefined || seededPendingSelection) {
        return;
      }
      seededPendingSelection = true;
      setPendingSelection(initialPendingSelection);
    }, [setPendingSelection]);

    useEffect(() => {
      pendingSelection = providerPendingSelection;
    }, [providerPendingSelection]);

    registryControls = useViewerRegistry({
      annotationAutosaveRef: createRef<AnnotationAutosaveCapabilities | null>(
        null,
      ),
      annotationRef: createRef<AnnotationCapability | null>(null),
      cancelPendingSelectionRequestForDocument,
      clearAnnotationAutosaveState,
      clearDocumentPageRestoreRuntime,
      clearDocumentHighlights,
      clearLocalUploadForDocument: () => {},
      clearPendingSelectionForDocument:
        clearPendingSelectionForDocument ??
        (useProviderPendingSelection
          ? clearProviderPendingSelectionForDocument
          : () => {}),
      docManagerRef,
      exportRef: createRef<ExportCapability | null>(null),
      handleDocumentPageChange: () => {},
      hydratedProjectRef: createRef<string | null>(null),
      localUploadBackendDocumentIdsRef: createRef(
        localUploadBackendDocumentIds,
      ),
      projectId: "project-1",
      restorePendingDocumentPage: () => false,
      scheduleAnnotationAutosave: () => {},
      scrollRef: createRef<ScrollCapability | null>(null),
      seedDocumentCurrentPage: () => {},
      selectedDocumentIdsLengthRef: createRef(0),
      setIsReady: () => {},
      setSelectedDocumentIds: () => {},
      syncPendingSelection: async () => {},
      removeClosedViewerDocument: (documentId) => {
        if (documentId in currentPageByDocument) {
          const nextPageByDocument = { ...currentPageByDocument };
          delete nextPageByDocument[documentId];
          commitCurrentPageByDocument(nextPageByDocument);
        }
        commitViewerState(applyViewerClosedDocument(viewerState, documentId));
      },
      commitAdapterViewerState: commitViewerState,
      upsertAdapterLoadSnapshot: (document) => {
        commitViewerState(
          upsertViewerDocument(
            viewerState,
            createViewerDocumentFromLoadSnapshot(
              document,
              viewerState.documents[document.id],
            ),
          ),
        );
      },
      viewerDocumentsRef,
      viewportRef: createRef<ViewportCapability | null>(null),
    });
    documentControls = useViewerDocumentControls({
      bufferCacheRef,
      closeViewerDocument: registryControls.closeViewerDocument,
      docManagerRef,
      setAdapterActiveDocument: (documentId) => {
        commitViewerState(applyViewerActiveDocument(viewerState, documentId));
      },
      syncFromManager:
        syncFromManagerOverride ?? registryControls.syncFromManager,
      viewerStateRef,
    });
    return null;
  }

  render(createElement(SelectionProvider, null, createElement(Harness)));
  registryControls.onViewerReady(registry);

  return {
    documentControls,
    getCurrentPageByDocument: () => currentPageByDocument,
    getPendingSelection: () => pendingSelection,
    getViewerState: () => viewerState,
    syncViewerRefs,
  };
}

function renderWorkspacePersistenceHarness({
  currentPageByDocument,
  localUploadBackendDocumentIds = {},
  projectDocuments,
  projectId,
  viewerState,
}: {
  currentPageByDocument: Record<string, number>;
  localUploadBackendDocumentIds?: Record<string, string>;
  projectDocuments: ReturnType<typeof documentFixture>[];
  projectId: string;
  viewerState: ViewerState;
}) {
  const hydratedProjectRef = createRef<string | null>(projectId);

  function Harness({
    nextCurrentPageByDocument,
    nextViewerState,
  }: {
    nextCurrentPageByDocument: Record<string, number>;
    nextViewerState: ViewerState;
  }) {
    useWorkspacePersistence({
      currentPageByDocument: nextCurrentPageByDocument,
      hydratedProjectRef,
      localUploadBackendDocumentIds,
      projectDocuments,
      projectId,
      viewerState: nextViewerState,
    });
    return null;
  }

  const view = render(
    createElement(Harness, {
      nextCurrentPageByDocument: currentPageByDocument,
      nextViewerState: viewerState,
    }),
  );

  return {
    rerender: (next: {
      currentPageByDocument: Record<string, number>;
      viewerState: ViewerState;
    }) => {
      view.rerender(
        createElement(Harness, {
          nextCurrentPageByDocument: next.currentPageByDocument,
          nextViewerState: next.viewerState,
        }),
      );
    },
  };
}

function assertProjectWorkspace(
  projectId: string,
  expected: {
    activeDocumentId: string | null;
    openDocumentIds: string[];
    pageByDocumentId: Record<string, number>;
  },
) {
  const workspace = useWorkspaceStateStore.getState().projects[projectId];
  assert.ok(workspace);
  assert.deepEqual(workspace.openDocumentIds, expected.openDocumentIds);
  assert.equal(workspace.activeDocumentId, expected.activeDocumentId);
  assert.deepEqual(workspace.pageByDocumentId, expected.pageByDocumentId);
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
    projects: {
      "project-1": {
        openDocumentIds: [documentId],
        activeDocumentId: documentId,
        pageByDocumentId: { [documentId]: 7 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
    },
  });
  const { documentControls, getViewerState } = renderCloseHarness({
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

  assert.equal(bufferCacheRef.current.has(documentId), false);
  assert.deepEqual(clearedHighlights, [
    { type: "viewer", viewerDocumentId: documentId },
  ]);
  assert.deepEqual(clearedAutosave, [documentId]);
  assert.deepEqual(clearedPageRuntime, [documentId]);
  assert.deepEqual(getViewerState().openDocumentIds, []);
  assert.equal(getViewerState().documents[documentId], undefined);
});

test("manual close clears provider pending selection for the closed document", async () => {
  const documentId = "backend-doc";
  const pendingSelection = createPendingSelection({
    identity: {
      type: "backend",
      backendDocumentId: documentId,
      viewerDocumentId: documentId,
    },
    pages: [
      {
        page_index: 0,
        rects: [{ x0: 0, x1: 1, y0: 0, y1: 1 }],
      },
    ],
    text: "Selected text",
  });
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
  const { documentControls, getPendingSelection } = renderCloseHarness({
    bufferCacheRef,
    clearAnnotationAutosaveState: () => {},
    clearDocumentHighlights: () => {},
    clearDocumentPageRestoreRuntime: () => {},
    docManager,
    initialPendingSelection: pendingSelection,
    initialViewerState,
    useProviderPendingSelection: true,
  });

  await waitFor(() => {
    assert.equal(getPendingSelection(), pendingSelection);
  });

  await act(async () => {
    await documentControls.closeDocument(documentId);
  });

  await waitFor(() => {
    assert.equal(getPendingSelection(), null);
  });
});

test("manual close preserves provider pending selection for another document", async () => {
  const documentId = "backend-doc";
  const unrelatedPendingSelection = createPendingSelection({
    identity: {
      type: "backend",
      backendDocumentId: "other-backend-doc",
      viewerDocumentId: "other-viewer-doc",
    },
    pages: [
      {
        page_index: 0,
        rects: [{ x0: 0, x1: 1, y0: 0, y1: 1 }],
      },
    ],
    text: "Other selected text",
  });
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
  const { documentControls, getPendingSelection } = renderCloseHarness({
    bufferCacheRef,
    clearAnnotationAutosaveState: () => {},
    clearDocumentHighlights: () => {},
    clearDocumentPageRestoreRuntime: () => {},
    docManager,
    initialPendingSelection: unrelatedPendingSelection,
    initialViewerState,
    useProviderPendingSelection: true,
  });

  await waitFor(() => {
    assert.equal(getPendingSelection(), unrelatedPendingSelection);
  });

  await act(async () => {
    await documentControls.closeDocument(documentId);
  });

  await waitFor(() => {
    assert.equal(getPendingSelection(), unrelatedPendingSelection);
  });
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
    projects: {
      "project-1": {
        openDocumentIds: [documentId],
        activeDocumentId: documentId,
        pageByDocumentId: { [documentId]: 5 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
    },
  });
  const { documentControls, getViewerState } = renderCloseHarness({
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

  assert.equal(bufferCacheRef.current.has(documentId), false);
  assert.deepEqual(clearedHighlights, [
    { type: "viewer", viewerDocumentId: documentId },
  ]);
  assert.deepEqual(clearedAutosave, [documentId]);
  assert.deepEqual(clearedPageRuntime, [documentId]);
  assert.deepEqual(getViewerState().openDocumentIds, []);
  assert.equal(getViewerState().documents[documentId], undefined);

  assert.ok(listeners.closed);
  listeners.closed(documentId);

  assert.deepEqual(clearedHighlights, [
    { type: "viewer", viewerDocumentId: documentId },
  ]);
  assert.deepEqual(clearedAutosave, [documentId]);
  assert.deepEqual(clearedPageRuntime, [documentId]);
  assert.deepEqual(getViewerState().openDocumentIds, []);
  assert.equal(getViewerState().documents[documentId], undefined);
});

test("close cleanup uses the pre-close backend identity for synced local uploads", async () => {
  const viewerDocumentId = "local-viewer-doc";
  const backendDocumentId = "backend-doc";
  const bufferCacheRef = createRef(
    new Map<string, ArrayBuffer>([[viewerDocumentId, new ArrayBuffer(3)]]),
  );
  const pendingSelection = createPendingSelection({
    identity: {
      type: "backend",
      backendDocumentId,
      viewerDocumentId: "previous-viewer-doc",
    },
    pages: [
      {
        page_index: 0,
        rects: [{ x0: 0, x1: 1, y0: 0, y1: 1 }],
      },
    ],
    text: "Selected text",
  });
  const initialViewerState: ViewerState = {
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
  };
  let open = true;
  const docManager = createDocumentManager({
    closeDocument: (documentId) => ({
      toPromise: async () => {
        assert.equal(documentId, viewerDocumentId);
        open = false;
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
    projects: {
      "project-1": {
        openDocumentIds: [backendDocumentId],
        activeDocumentId: backendDocumentId,
        pageByDocumentId: { [backendDocumentId]: 8 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
    },
  });
  const { documentControls, getPendingSelection, getViewerState } =
    renderCloseHarness({
    bufferCacheRef,
    clearAnnotationAutosaveState: () => {},
    clearDocumentHighlights: () => {},
    clearDocumentPageRestoreRuntime: () => {},
    docManager,
    initialPendingSelection: pendingSelection,
    initialViewerState,
    localUploadBackendDocumentIds: {
      [viewerDocumentId]: backendDocumentId,
    },
    useProviderPendingSelection: true,
  });

  await waitFor(() => {
    assert.equal(getPendingSelection(), pendingSelection);
  });

  await act(async () => {
    await documentControls.closeDocument(viewerDocumentId);
  });

  assert.equal(bufferCacheRef.current.has(viewerDocumentId), false);
  assert.deepEqual(getViewerState().openDocumentIds, []);
  assert.deepEqual(getViewerState().documents, {});
  await waitFor(() => {
    assert.equal(getPendingSelection(), null);
  });
});

test("manual close persists synced local preview backend preferences through the workspace bridge", async () => {
  const projectId = "project-1";
  const viewerDocumentId = "local-viewer-doc";
  const backendDocumentId = "backend-doc";
  const remainingDocumentId = "remaining-doc";
  const bufferCacheRef = createRef(
    new Map<string, ArrayBuffer>([[viewerDocumentId, new ArrayBuffer(3)]]),
  );
  const projectDocuments = [
    documentFixture(backendDocumentId),
    documentFixture(remainingDocumentId),
  ];
  const initialCurrentPageByDocument = {
    [viewerDocumentId]: 8,
    [remainingDocumentId]: 3,
  };
  const initialViewerState: ViewerState = {
    activeDocumentId: viewerDocumentId,
    openDocumentIds: [viewerDocumentId, remainingDocumentId],
    documents: {
      [viewerDocumentId]: createLocalUploadViewerDocumentSnapshot({
        viewerId: viewerDocumentId,
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
      [remainingDocumentId]: createProjectViewerDocumentSnapshot({
        id: remainingDocumentId,
        name: "Remaining.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
  let closed = false;
  const docManager = createDocumentManager({
    closeDocument: (documentId) => ({
      toPromise: async () => {
        assert.equal(documentId, viewerDocumentId);
        closed = true;
      },
    }),
    getActiveDocumentId: () =>
      closed ? remainingDocumentId : viewerDocumentId,
    getDocumentOrder: () =>
      closed ? [remainingDocumentId] : [viewerDocumentId, remainingDocumentId],
    getOpenDocuments: () =>
      closed
        ? [
            {
              id: remainingDocumentId,
              name: "Remaining.pdf",
              status: "loaded",
              error: null,
            },
          ]
        : [
            {
              id: viewerDocumentId,
              name: "Local.pdf",
              status: "loaded",
              error: null,
            },
            {
              id: remainingDocumentId,
              name: "Remaining.pdf",
              status: "loaded",
              error: null,
            },
          ],
    isDocumentOpen: (documentId) =>
      closed
        ? documentId === remainingDocumentId
        : documentId === viewerDocumentId || documentId === remainingDocumentId,
  });
  useWorkspaceStateStore.setState({
    activeProjectId: projectId,
    projects: {
      [projectId]: {
        openDocumentIds: [backendDocumentId, remainingDocumentId],
        activeDocumentId: backendDocumentId,
        pageByDocumentId: {
          [backendDocumentId]: 1,
          [remainingDocumentId]: 3,
        },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
    },
  });
  const persistence = renderWorkspacePersistenceHarness({
    currentPageByDocument: initialCurrentPageByDocument,
    localUploadBackendDocumentIds: {
      [viewerDocumentId]: backendDocumentId,
    },
    projectDocuments,
    projectId,
    viewerState: initialViewerState,
  });
  await waitFor(() => {
    assertProjectWorkspace(projectId, {
      openDocumentIds: [backendDocumentId, remainingDocumentId],
      activeDocumentId: backendDocumentId,
      pageByDocumentId: {
        [backendDocumentId]: 8,
        [remainingDocumentId]: 3,
      },
    });
  });
  const { documentControls, getCurrentPageByDocument, getViewerState } =
    renderCloseHarness({
      bufferCacheRef,
      clearAnnotationAutosaveState: () => {},
      clearDocumentHighlights: () => {},
      clearDocumentPageRestoreRuntime: () => {},
      docManager,
      initialCurrentPageByDocument,
      initialViewerState,
      localUploadBackendDocumentIds: {
        [viewerDocumentId]: backendDocumentId,
      },
    });

  await documentControls.closeDocument(viewerDocumentId);

  const nextViewerState = getViewerState();
  const nextCurrentPageByDocument = getCurrentPageByDocument();
  assert.equal(bufferCacheRef.current.has(viewerDocumentId), false);
  assert.deepEqual(nextViewerState.openDocumentIds, [remainingDocumentId]);
  assert.equal(nextViewerState.activeDocumentId, remainingDocumentId);
  assert.equal(nextViewerState.documents[viewerDocumentId], undefined);
  assert.deepEqual(nextCurrentPageByDocument, {
    [remainingDocumentId]: 3,
  });

  persistence.rerender({
    currentPageByDocument: nextCurrentPageByDocument,
    viewerState: nextViewerState,
  });

  await waitFor(() => {
    assertProjectWorkspace(projectId, {
      openDocumentIds: [remainingDocumentId],
      activeDocumentId: remainingDocumentId,
      pageByDocumentId: {
        [remainingDocumentId]: 3,
      },
    });
  });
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
  useWorkspaceStateStore.setState({});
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
