import { createElement, useEffect, useState, type RefObject } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render } from "@testing-library/react";
import assert from "node:assert/strict";

import type { PendingSelection } from "@/lib/chat-scope";
import {
  createViewerDocumentFromLoadSnapshot,
  createProjectViewerDocumentSnapshot,
  upsertViewerDocument,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import type { LocalUploadDraft } from "@/sections/pdf-viewer/upload/local-upload-types";
import {
  useLocalUploadDraftCleanup,
  useLocalUploadDrafts,
} from "@/sections/pdf-viewer/upload/use-local-upload-drafts";
import { useAnnotationAutosave } from "@/sections/pdf-viewer/annotations/use-annotation-autosave";
import type {
  AnnotationAutosaveCapabilities,
  AnnotationCapability,
  DocumentManagerCapability,
  EmbedPdfDocumentState,
  ExportCapability,
  PluginRegistry,
} from "./pdf-viewer/embedpdf-capabilities";
import type { ViewerHighlightAnnotationRef } from "./pdf-viewer/types";
import { usePendingSelectionDocumentCleanup } from "./pdf-viewer/use-pending-selection-document-cleanup";
import { useTransientHighlights } from "./pdf-viewer/use-transient-highlights";
import { useViewerDocumentControls } from "./pdf-viewer/use-viewer-document-controls";
import { useViewerRegistry } from "./pdf-viewer/use-viewer-registry";
import {
  applyViewerActiveDocument,
  applyViewerClosedDocument,
} from "./pdf-viewer/viewer-runtime-state";
import { useWorkspacePersistence } from "./pdf-viewer/use-workspace-persistence";
import { createRef, documentFixture } from "./pdf-viewer-test-utils";
import { SelectionProvider, useSelection } from "./selection";

export type ClosedDocumentListener = Parameters<
  DocumentManagerCapability["onDocumentClosed"]
>[0];

export function createDocumentManager(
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

export function openDocumentState(
  document: EmbedPdfDocumentState,
): ViewerState {
  return {
    activeDocumentId: document.id,
    openDocumentIds: [document.id],
    documents: {
      [document.id]: createProjectViewerDocumentSnapshot(document),
    },
  };
}

export function highlightRefFixture(
  id: string,
): ViewerHighlightAnnotationRef {
  return {
    id,
    pageIndex: 0,
    rect: {
      origin: { x: 1, y: 2 },
      size: { width: 3, height: 4 },
    },
    segmentRects: [],
    contents: "Selected text",
  };
}

function createCloseCleanupQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
}

export function renderCloseHarness({
  annotation,
  annotationAutosave,
  bufferCacheRef,
  docManager,
  initialCurrentPageByDocument = {},
  initialDirtyAutosaveDocumentId,
  initialHighlightRefs = {},
  initialLocalUploadDrafts = [],
  initialPendingSelection,
  initialViewerState,
  localUploadBackendDocumentIds = {},
  syncFromManagerOverride,
  useProviderPendingSelection = false,
}: {
  annotation?: AnnotationCapability | null;
  annotationAutosave?: AnnotationAutosaveCapabilities | null;
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  docManager: DocumentManagerCapability;
  initialCurrentPageByDocument?: Record<string, number>;
  initialDirtyAutosaveDocumentId?: string;
  initialHighlightRefs?: Record<string, ViewerHighlightAnnotationRef[]>;
  initialLocalUploadDrafts?: LocalUploadDraft[];
  initialPendingSelection?: PendingSelection | null;
  initialViewerState: ViewerState;
  localUploadBackendDocumentIds?: Record<string, string>;
  syncFromManagerOverride?: () => void;
  useProviderPendingSelection?: boolean;
}) {
  let viewerState = initialViewerState;
  let currentPageByDocument = initialCurrentPageByDocument;
  let pendingSelection: PendingSelection | null = null;
  let highlightRefsRef: RefObject<Record<string, ViewerHighlightAnnotationRef[]>> =
    createRef({});
  let localUploadDraftsRef: RefObject<Record<string, LocalUploadDraft>> =
    createRef({});
  let seededAutosave = false;
  let seededHighlights = false;
  let seededLocalUploads = false;
  let seededPendingSelection = false;
  const viewerStateRef = createRef(viewerState);
  const viewerDocumentsRef = createRef(viewerState.documents);
  const docManagerRef = createRef<DocumentManagerCapability | null>(null);
  const annotationRef = createRef<AnnotationCapability | null>(
    annotation ?? null,
  );
  const annotationAutosaveRef =
    createRef<AnnotationAutosaveCapabilities | null>(
      annotationAutosave ?? null,
    );
  const localUploadBackendDocumentIdsRef = createRef(
    localUploadBackendDocumentIds,
  );
  const registry = createRegistry({
    "document-manager": plugin(docManager),
    ...(annotation ? { annotation: plugin(annotation) } : {}),
    ...(annotationAutosave?.exportApi
      ? { export: plugin(annotationAutosave.exportApi) }
      : {}),
  });
  let registryControls!: ReturnType<typeof useViewerRegistry>;
  let documentControls!: ReturnType<typeof useViewerDocumentControls>;
  const queryClient = createCloseCleanupQueryClient();
  let setRenderedViewerState: ((nextViewerState: ViewerState) => void) | null =
    null;

  const syncViewerRefs = () => {
    viewerStateRef.current = viewerState;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const commitViewerState = (next: ViewerState) => {
    viewerState = next;
    syncViewerRefs();
    setRenderedViewerState?.(next);
  };
  const commitCurrentPageByDocument = (next: Record<string, number>) => {
    currentPageByDocument = next;
  };

  function Harness() {
    const [renderedViewerState, setCurrentRenderedViewerState] =
      useState(viewerState);
    setRenderedViewerState = setCurrentRenderedViewerState;
    viewerState = renderedViewerState;
    syncViewerRefs();

    const {
      clearPendingSelection,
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

    const localUploadDrafts = useLocalUploadDrafts();
    localUploadDraftsRef = localUploadDrafts.localUploadDraftsRef;
    useLocalUploadDraftCleanup({
      apiUrl: "http://api.test",
      clearAllLocalUploadDrafts: localUploadDrafts.clearAllLocalUploadDrafts,
      forgetLocalUploadDraft: localUploadDrafts.forgetLocalUploadDraft,
      localUploadDraftsByTempId: localUploadDrafts.localUploadDraftsByTempId,
      openViewerDocumentIds: renderedViewerState.openDocumentIds,
      projectId: "project-1",
    });
    useEffect(() => {
      if (seededLocalUploads) {
        return;
      }
      seededLocalUploads = true;
      for (const draft of initialLocalUploadDrafts) {
        localUploadDrafts.rememberLocalUploadDraft(draft);
      }
    }, [localUploadDrafts.rememberLocalUploadDraft]);

    const transientHighlights = useTransientHighlights({
      annotationRef,
      localUploadBackendDocumentIdsRef,
      viewerState: renderedViewerState,
      viewerDocumentsRef,
    });
    highlightRefsRef = transientHighlights.highlightRefs;
    useEffect(() => {
      if (seededHighlights) {
        return;
      }
      seededHighlights = true;
      for (const [documentId, refs] of Object.entries(initialHighlightRefs)) {
        transientHighlights.setDocumentHighlightRefs(documentId, refs);
      }
    }, [transientHighlights.setDocumentHighlightRefs]);

    const annotationAutosaveState = useAnnotationAutosave({
      annotationAutosaveRef,
      apiUrl: "http://api.test",
      clearDocumentHighlights: transientHighlights.clearDocumentHighlights,
      highlightRefs: transientHighlights.highlightRefs,
      localUploadBackendDocumentIdsRef,
      restoreDocumentHighlights: transientHighlights.restoreDocumentHighlights,
      viewerState: renderedViewerState,
      viewerDocumentsRef,
    });
    useEffect(() => {
      if (!initialDirtyAutosaveDocumentId || seededAutosave) {
        return;
      }
      seededAutosave = true;
      annotationAutosaveState.scheduleAnnotationAutosave(
        initialDirtyAutosaveDocumentId,
      );
    }, [annotationAutosaveState.scheduleAnnotationAutosave]);

    usePendingSelectionDocumentCleanup({
      clearPendingSelection,
      localUploadBackendDocumentIds,
      pendingSelection: useProviderPendingSelection
        ? providerPendingSelection
        : null,
      viewerState: renderedViewerState,
    });

    registryControls = useViewerRegistry({
      annotationAutosaveRef,
      annotationRef,
      docManagerRef,
      exportRef: createRef<ExportCapability | null>(null),
      handleDocumentPageChange: () => {},
      restorePendingDocumentPage: () => false,
      scheduleAnnotationAutosave: () => {},
      scrollRef: createRef<ScrollCapability | null>(null),
      seedDocumentCurrentPage: () => {},
      setIsReady: () => {},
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

  render(
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(SelectionProvider, null, createElement(Harness)),
    ),
  );
  act(() => {
    registryControls.onViewerReady(registry);
  });

  return {
    documentControls,
    getCurrentPageByDocument: () => currentPageByDocument,
    getHighlightRefs: () => highlightRefsRef.current,
    getLocalUploadDrafts: () => localUploadDraftsRef.current,
    getPendingSelection: () => pendingSelection,
    getViewerState: () => viewerState,
    syncViewerRefs,
  };
}

export function renderWorkspacePersistenceHarness({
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

export function assertProjectWorkspace(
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
