import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  createElement,
  createRef as createReactRef,
  memo,
  type Dispatch,
  type SetStateAction,
} from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";
import type { PDFViewerRef } from "@embedpdf/react-pdf-viewer";
import { render } from "@testing-library/react";
import { renderToString } from "react-dom/server";

import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  createViewerDocumentFromLoadSnapshot,
  createViewerState,
  upsertViewerDocument,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  PdfViewerActionsContext,
  PdfViewerStateContext,
  usePdfViewerActions,
} from "./PdfViewer";
import {
  applyViewerActiveDocument,
  applyViewerClosedDocument,
} from "./pdf-viewer/viewer-runtime-state";
import {
  type AnnotationAutosaveCapabilities,
  type AnnotationCapability,
  type DocumentManagerCapability,
  type ExportCapability,
  type PluginRegistry,
} from "./pdf-viewer/embedpdf-capabilities";
import type { ClearDocumentHighlightsTarget } from "./pdf-viewer/types";
import type { PdfViewerStateContextValue } from "./pdf-viewer/types";
import { useDocumentHighlightActions } from "./pdf-viewer/use-document-highlight-actions";
import {
  createPdfViewerActionsTestValue,
  createRef,
  documentFixture,
} from "./pdf-viewer-test-utils";
import { useViewerRegistry } from "./pdf-viewer/use-viewer-registry";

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

const stablePdfActions = createPdfViewerActionsTestValue();

function stateValueFixture(stateVersion: number): PdfViewerStateContextValue {
  return {
    currentPageByDocument:
      stateVersion === 0 ? {} : { "viewer-doc-1": stateVersion },
    isReady: stateVersion > 0,
    localUploadListStateByTempId: {},
    viewerKey: "project-1",
    viewerRef: createReactRef<PDFViewerRef | null>(),
    viewerState:
      stateVersion === 0
        ? createViewerState()
        : {
            activeDocumentId: null,
            openDocumentIds: [`viewer-doc-${stateVersion}`],
            documents: {},
          },
  };
}

test("action-only PDF viewer consumers do not rerender on state context churn", () => {
  let renderCount = 0;
  const ActionOnlyConsumer = memo(function ActionOnlyConsumer() {
    usePdfViewerActions();
    renderCount += 1;
    return null;
  });

  function Harness({ stateVersion }: { stateVersion: number }) {
    return createElement(
      PdfViewerStateContext.Provider,
      { value: stateValueFixture(stateVersion) },
      createElement(
        PdfViewerActionsContext.Provider,
        { value: stablePdfActions },
        createElement(ActionOnlyConsumer),
      ),
    );
  }

  const view = render(createElement(Harness, { stateVersion: 0 }));

  assert.equal(renderCount, 1);

  view.rerender(createElement(Harness, { stateVersion: 1 }));

  assert.equal(renderCount, 1);
});

test("viewer registry does not register annotation autosave without export capability", () => {
  const annotationListeners: Array<
    Parameters<NonNullable<AnnotationCapability["onAnnotationEvent"]>>[0]
  > = [];
  const annotation: AnnotationCapability = {
    forDocument: () => ({
      createAnnotation: () => ({}),
    }),
    onAnnotationEvent: (listener) => {
      annotationListeners.push(listener);
      return () => {};
    },
  };
  const docManager = createDocumentManager({
    getActiveDocumentId: () => "doc-1",
  });
  const registry = createRegistry({
    annotation: plugin(annotation),
    "document-manager": plugin(docManager),
  });
  const annotationAutosaveRef =
    createRef<AnnotationAutosaveCapabilities | null>(null);
  const annotationRef = createRef<AnnotationCapability | null>(null);
  const exportRef = createRef<ExportCapability | null>(null);
  let scheduledDocumentId: string | null = null;
  let isReady = false;
  const viewerDocumentsRef = createRef<ViewerState["documents"]>({});
  let controls!: ReturnType<typeof useViewerRegistry>;

  function Harness() {
    controls = useViewerRegistry({
      annotationAutosaveRef,
      annotationRef,
      cancelPendingSelectionRequestForDocument: () => {},
      clearAnnotationAutosaveState: () => {},
      clearDocumentPageRestoreRuntime: () => {},
      clearDocumentHighlights: () => {},
      clearLocalUploadForDocument: () => {},
      clearPendingSelectionForDocument: () => {},
      docManagerRef: createRef<DocumentManagerCapability | null>(null),
      exportRef,
      handleDocumentPageChange: () => {},
      hydratedProjectRef: createRef<string | null>(null),
      projectId: "project-1",
      restorePendingDocumentPage: () => false,
      scheduleAnnotationAutosave: (documentId) => {
        scheduledDocumentId = documentId;
      },
      scrollRef: createRef<ScrollCapability | null>(null),
      seedDocumentCurrentPage: () => {},
      selectedDocumentIdsLengthRef: createRef(0),
      setIsReady: (action) => {
        isReady = typeof action === "function" ? action(isReady) : action;
      },
      setSelectedDocumentIds: () => {},
      syncPendingSelection: async () => {},
      removeClosedViewerDocument: () => {},
      commitAdapterViewerState: () => {},
      upsertAdapterLoadSnapshot: () => {},
      viewerDocumentsRef,
      viewportRef: createRef<ViewportCapability | null>(null),
    });
    return null;
  }

  renderToString(createElement(Harness));
  controls.onViewerReady(registry);

  assert.equal(isReady, true);
  assert.equal(annotationRef.current, annotation);
  assert.equal(exportRef.current, null);
  assert.equal(annotationAutosaveRef.current, null);
  assert.equal(annotationListeners.length, 0);
  assert.equal(scheduledDocumentId, null);
});

test("viewer registry adapter close event owns observable cleanup", () => {
  let open = true;
  let closedListener: ((documentId: string) => void) | null = null;
  const docManager = createDocumentManager({
    getActiveDocumentId: () => (open ? "backend-doc" : null),
    getDocumentOrder: () => (open ? ["backend-doc"] : []),
    getOpenDocuments: () =>
      open
        ? [
            {
              id: "backend-doc",
              name: "Backend.pdf",
              status: "loaded",
              error: null,
            },
          ]
        : [],
    onDocumentClosed: (listener) => {
      closedListener = listener;
      return () => {};
    },
  });
  const registry = createRegistry({
    "document-manager": plugin(docManager),
  });
  const initialViewerState: ViewerState = {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    documents: {
      "backend-doc": createProjectViewerDocumentSnapshot({
        id: "backend-doc",
        name: "Backend.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
  let viewerState = initialViewerState;
  const viewerDocumentsRef = createRef(viewerState.documents);
  const commitViewerState = (next: ViewerState) => {
    viewerState = next;
    viewerDocumentsRef.current = next.documents;
  };
  const clearedHighlights: ClearDocumentHighlightsTarget[] = [];
  const clearedAutosave: string[] = [];
  const clearedPageRuntime: string[] = [];
  let controls!: ReturnType<typeof useViewerRegistry>;
  function Harness() {
    controls = useViewerRegistry({
      annotationAutosaveRef: createRef<AnnotationAutosaveCapabilities | null>(
        null,
      ),
      annotationRef: createRef<AnnotationCapability | null>(null),
      cancelPendingSelectionRequestForDocument: () => {},
      clearAnnotationAutosaveState: (documentId) => {
        clearedAutosave.push(documentId);
      },
      clearDocumentPageRestoreRuntime: (documentId) => {
        clearedPageRuntime.push(documentId);
      },
      clearDocumentHighlights: (target) => {
        clearedHighlights.push(target);
      },
      clearLocalUploadForDocument: () => {},
      clearPendingSelectionForDocument: () => {},
      docManagerRef: createRef<DocumentManagerCapability | null>(null),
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
      removeClosedViewerDocument: (documentId) => {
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
    return null;
  }

  renderToString(createElement(Harness));
  controls.onViewerReady(registry);
  assert.ok(closedListener);
  const notifyClosed = closedListener as unknown as (
    documentId: string,
  ) => void;

  open = false;
  notifyClosed("backend-doc");

  assert.deepEqual(clearedHighlights, [
    { type: "viewer", viewerDocumentId: "backend-doc" },
  ]);
  assert.deepEqual(clearedAutosave, ["backend-doc"]);
  assert.deepEqual(clearedPageRuntime, ["backend-doc"]);
  assert.deepEqual(viewerState.openDocumentIds, []);
  assert.equal(viewerState.documents["backend-doc"], undefined);
});

test("citation highlights map backend ids to open synced local viewer ids", async () => {
  const activeDocumentIds: string[] = [];
  const clearedTargets: ClearDocumentHighlightsTarget[] = [];
  const openedDocumentIds: string[] = [];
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
  const viewerDocumentsRef = createRef(viewerState.documents);
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const docManager: DocumentManagerCapability = {
    closeDocument: () => ({ toPromise: async () => undefined }),
    getActiveDocumentId: () => activeDocumentIds.at(-1) ?? null,
    getDocumentOrder: () => ["viewer-temp"],
    getOpenDocuments: () => [
      {
        id: "viewer-temp",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      },
    ],
    isDocumentOpen: (documentId) => documentId === "viewer-temp",
    onActiveDocumentChanged: () => () => {},
    onDocumentClosed: () => () => {},
    onDocumentError: () => () => {},
    onDocumentOpened: () => () => {},
    onDocumentOrderChanged: () => () => {},
    openDocumentBuffer: () => ({ toPromise: async () => undefined }),
    setActiveDocument: (documentId) => {
      activeDocumentIds.push(documentId);
    },
  };
  const scroll = {
    forDocument: (documentId: string) => ({
      scrollToPage: () => {
        scrolledDocumentIds.push(documentId);
      },
    }),
  } as unknown as ScrollCapability;
  let controls!: ReturnType<typeof useDocumentHighlightActions>;

  function Harness() {
    controls = useDocumentHighlightActions({
      annotationRef: createRef<AnnotationCapability | null>(null),
      clearDocumentHighlights: (target) => {
        clearedTargets.push(target);
      },
      docManagerRef: createRef(docManager),
      localUploadBackendDocumentIdsRef: createRef({
        "viewer-temp": "backend-doc",
      }),
      openBackendDocument: async (document) => {
        openedDocumentIds.push(document.id);
        return {
          ok: true,
          status: "opened",
          viewerDocumentId: document.id,
        };
      },
      projectDocumentsRef: createRef([documentFixture("backend-doc")]),
      scrollRef: createRef(scroll),
      setAdapterActiveDocument: (documentId) => {
        setViewerState((current) =>
          applyViewerActiveDocument(current, documentId),
        );
      },
      setDocumentHighlightRefs: () => {},
      viewerDocumentsRef,
    });
    return null;
  }

  renderToString(createElement(Harness));

  await controls.highlightBackendDocumentRegions("backend-doc", [], {
    pageIndices: [2],
  });

  assert.deepEqual(openedDocumentIds, []);
  assert.deepEqual(activeDocumentIds, ["viewer-temp"]);
  assert.deepEqual(clearedTargets, [
    { type: "viewer", viewerDocumentId: "viewer-temp" },
  ]);
  assert.equal(viewerState.activeDocumentId, "viewer-temp");
  assert.deepEqual(scrolledDocumentIds, ["viewer-temp"]);
});

test("closed backend document highlights open to a viewer id before highlight behavior", async () => {
  const events: string[] = [];
  let documentOrder: string[] = [];
  let viewerState: ViewerState = {
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {},
  };
  const viewerDocumentsRef = createRef(viewerState.documents);
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const docManager: DocumentManagerCapability = {
    closeDocument: () => ({ toPromise: async () => undefined }),
    getActiveDocumentId: () => null,
    getDocumentOrder: () => documentOrder,
    getOpenDocuments: () => [],
    isDocumentOpen: (documentId) => documentOrder.includes(documentId),
    onActiveDocumentChanged: () => () => {},
    onDocumentClosed: () => () => {},
    onDocumentError: () => () => {},
    onDocumentOpened: () => () => {},
    onDocumentOrderChanged: () => () => {},
    openDocumentBuffer: () => ({ toPromise: async () => undefined }),
    setActiveDocument: (documentId) => {
      events.push(`active:${documentId}`);
    },
  };
  const scroll = {
    forDocument: (documentId: string) => ({
      scrollToPage: () => {
        events.push(`scroll:${documentId}`);
      },
    }),
  } as unknown as ScrollCapability;
  let controls!: ReturnType<typeof useDocumentHighlightActions>;

  function Harness() {
    controls = useDocumentHighlightActions({
      annotationRef: createRef<AnnotationCapability | null>(null),
      clearDocumentHighlights: (target) => {
        events.push(
          target.type === "viewer"
            ? `clear:${target.viewerDocumentId}`
            : `clear:${target.type}`,
        );
      },
      docManagerRef: createRef(docManager),
      openBackendDocument: async (document) => {
        events.push(`open:${document.id}`);
        documentOrder = [document.id];
        setViewerState((current) => ({
          ...current,
          openDocumentIds: [document.id],
          documents: {
            ...current.documents,
            [document.id]: createProjectViewerDocumentSnapshot({
              id: document.id,
              name: document.title,
              status: "loaded",
              error: null,
            }),
          },
        }));
        return {
          ok: true,
          status: "opened",
          viewerDocumentId: document.id,
        };
      },
      projectDocumentsRef: createRef([documentFixture("backend-doc")]),
      scrollRef: createRef(scroll),
      setAdapterActiveDocument: (documentId) => {
        setViewerState((current) =>
          applyViewerActiveDocument(current, documentId),
        );
      },
      setDocumentHighlightRefs: () => {},
      viewerDocumentsRef,
    });
    return null;
  }

  renderToString(createElement(Harness));

  await controls.highlightBackendDocumentRegions("backend-doc", [], {
    pageIndices: [1],
  });

  assert.deepEqual(events, [
    "open:backend-doc",
    "active:backend-doc",
    "clear:backend-doc",
    "scroll:backend-doc",
  ]);
  assert.equal(viewerState.activeDocumentId, "backend-doc");
});
