import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { act, waitFor } from "@testing-library/react";

import { createPendingSelection } from "@/lib/chat-scope";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import type {
  AnnotationAutosaveCapabilities,
  AnnotationCapability,
} from "./pdf-viewer/embedpdf-capabilities";
import {
  assertProjectWorkspace,
  createDocumentManager,
  highlightRefFixture,
  openDocumentState,
  renderCloseHarness,
  renderWorkspacePersistenceHarness,
  type ClosedDocumentListener,
} from "./pdf-viewer-close-cleanup-test-helpers";
import { createRef, documentFixture } from "./pdf-viewer-test-utils";

test("manual close removes viewer state and clears transient document state", async () => {
  const documentId = "backend-doc";
  const bufferCacheRef = createRef(
    new Map<string, ArrayBuffer>([[documentId, new ArrayBuffer(3)]]),
  );
  const purgedAnnotations: Array<{
    annotationId: string;
    documentId: string;
    pageIndex: number;
  }> = [];
  const annotation: AnnotationCapability = {
    forDocument: (targetDocumentId) => ({
      createAnnotation: () => ({}),
      purgeAnnotation: (pageIndex, annotationId) => {
        purgedAnnotations.push({
          annotationId,
          documentId: targetDocumentId,
          pageIndex,
        });
      },
    }),
  };
  const annotationAutosave: AnnotationAutosaveCapabilities = {
    annotation,
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(1) }),
    },
  };
  let open = true;
  const listeners: { closed?: ClosedDocumentListener } = {};
  const initialViewerState: ViewerState = {
    activeDocumentId: documentId,
    openDocumentIds: [documentId, "other-backend-doc"],
    documents: {
      [documentId]: createProjectViewerDocumentSnapshot({
        id: documentId,
        name: "Backend.pdf",
        status: "loaded",
        error: null,
      }),
      "other-backend-doc": createProjectViewerDocumentSnapshot({
        id: "other-backend-doc",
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
  const {
    documentControls,
    getCurrentPageByDocument,
    getHighlightRefs,
    getViewerState,
  } = renderCloseHarness({
    annotation,
    annotationAutosave,
    bufferCacheRef,
    docManager,
    initialCurrentPageByDocument: { [documentId]: 7 },
    initialDirtyAutosaveDocumentId: documentId,
    initialHighlightRefs: {
      [documentId]: [highlightRefFixture("highlight-1")],
    },
    initialViewerState,
  });

  await waitFor(() => {
    assert.equal(getHighlightRefs()[documentId]?.length, 1);
  });

  await act(async () => {
    await documentControls.closeDocument(documentId);
  });

  assert.equal(bufferCacheRef.current.has(documentId), false);
  await waitFor(() => {
    assert.deepEqual(purgedAnnotations, [
      { annotationId: "highlight-1", documentId, pageIndex: 0 },
    ]);
  });
  assert.equal(getHighlightRefs()[documentId], undefined);
  assert.deepEqual(getCurrentPageByDocument(), {});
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
  const initialViewerState: ViewerState = {
    activeDocumentId: documentId,
    openDocumentIds: [documentId, "other-backend-doc"],
    documents: {
      [documentId]: createProjectViewerDocumentSnapshot({
        id: documentId,
        name: "Backend.pdf",
        status: "loaded",
        error: null,
      }),
      "other-backend-doc": createProjectViewerDocumentSnapshot({
        id: "other-backend-doc",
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
    getActiveDocumentId: () => (open ? documentId : "other-backend-doc"),
    getDocumentOrder: () =>
      open ? [documentId, "other-backend-doc"] : ["other-backend-doc"],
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
              id: "other-backend-doc",
              name: "Other.pdf",
              status: "loaded",
              error: null,
            },
          ]
        : [
            {
              id: "other-backend-doc",
              name: "Other.pdf",
              status: "loaded",
              error: null,
            },
          ],
    isDocumentOpen: (candidateId) => open && candidateId === documentId,
  });
  const { documentControls, getPendingSelection } = renderCloseHarness({
    bufferCacheRef,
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
  const initialViewerState: ViewerState = {
    activeDocumentId: documentId,
    openDocumentIds: [documentId, "other-backend-doc"],
    documents: {
      [documentId]: createProjectViewerDocumentSnapshot({
        id: documentId,
        name: "Backend.pdf",
        status: "loaded",
        error: null,
      }),
      "other-backend-doc": createProjectViewerDocumentSnapshot({
        id: "other-backend-doc",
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
    getActiveDocumentId: () => (open ? documentId : "other-backend-doc"),
    getDocumentOrder: () =>
      open ? [documentId, "other-backend-doc"] : ["other-backend-doc"],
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
              id: "other-backend-doc",
              name: "Other.pdf",
              status: "loaded",
              error: null,
            },
          ]
        : [
            {
              id: "other-backend-doc",
              name: "Other.pdf",
              status: "loaded",
              error: null,
            },
          ],
    isDocumentOpen: (candidateId) =>
      open
        ? candidateId === documentId || candidateId === "other-backend-doc"
        : candidateId === "other-backend-doc",
  });
  const { documentControls, getPendingSelection } = renderCloseHarness({
    bufferCacheRef,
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

test("close cleanup uses the pre-close backend identity for synced local uploads", async () => {
  const viewerDocumentId = "local-viewer-doc";
  const backendDocumentId = "backend-doc";
  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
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
  const {
    documentControls,
    getLocalUploadDrafts,
    getPendingSelection,
    getViewerState,
  } = renderCloseHarness({
    bufferCacheRef,
    docManager,
    initialLocalUploadDrafts: [
      {
        tempId: viewerDocumentId,
        projectId: "project-1",
        fileName: "Local.pdf",
        file,
        backendDocumentId,
      },
    ],
    initialPendingSelection: pendingSelection,
    initialViewerState,
    localUploadBackendDocumentIds: {
      [viewerDocumentId]: backendDocumentId,
    },
    useProviderPendingSelection: true,
  });

  await waitFor(() => {
    assert.equal(getPendingSelection(), pendingSelection);
    assert.equal(getLocalUploadDrafts()[viewerDocumentId]?.file, file);
  });

  await act(async () => {
    await documentControls.closeDocument(viewerDocumentId);
  });

  assert.equal(bufferCacheRef.current.has(viewerDocumentId), false);
  assert.deepEqual(getLocalUploadDrafts(), {});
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
      docManager,
      initialCurrentPageByDocument,
      initialViewerState,
      localUploadBackendDocumentIds: {
        [viewerDocumentId]: backendDocumentId,
      },
    });

  await act(async () => {
    await documentControls.closeDocument(viewerDocumentId);
  });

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

test("manual close stays UI-safe when manager sync throws", async (t) => {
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
    docManager,
    initialViewerState,
  });

  await act(async () => {
    await assert.doesNotReject(() =>
      documentControls.closeDocument(documentId),
    );
  });

  assert.equal(bufferCacheRef.current.has(documentId), false);
  assert.ok(consoleError.mock.callCount() >= 1);
});
