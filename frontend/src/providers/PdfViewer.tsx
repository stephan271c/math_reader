"use client";

import {
  createContext,
  useContext,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";
import type { PDFViewerRef } from "@embedpdf/react-pdf-viewer";
import { useSearchParams } from "next/navigation";

import { useExtractionSettings } from "@/hooks/use-extraction-settings";
import {
  activeViewerDocumentSnapshot,
  backendDocumentIdForViewerId as selectBackendDocumentIdForViewerId,
  isPersistableViewerDocument,
  openViewerDocumentIdForBackendId,
} from "@/lib/pdf-viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { useProject, useSelection } from "@/providers/Project";
import type {
  AnnotationAutosaveCapabilities,
  AnnotationCapability,
  DocumentManagerCapability,
  ExportCapability,
  PluginRegistry,
} from "./pdf-viewer/embedpdf-capabilities";
import { useAnnotationAutosave } from "./pdf-viewer/use-annotation-autosave";
import { useChatAnchors } from "./pdf-viewer/use-chat-anchors";
import { useDocumentHighlightActions } from "./pdf-viewer/use-document-highlight-actions";
import { useDocumentOpenActions } from "./pdf-viewer/use-document-open-actions";
import { useProjectDocumentHydration } from "./pdf-viewer/use-project-document-hydration";
import { useSelectionResolution } from "./pdf-viewer/use-selection-resolution";
import { useTransientHighlights } from "./pdf-viewer/use-transient-highlights";
import { useViewerDocumentGeometry } from "./pdf-viewer/use-viewer-document-geometry";
import { useViewerDocuments } from "./pdf-viewer/use-viewer-documents";
import { useViewerRegistry } from "./pdf-viewer/use-viewer-registry";
import { useWorkspacePersistence } from "./pdf-viewer/use-workspace-persistence";
import type {
  PdfViewerActionsContextValue,
  PdfViewerContextType,
  PdfViewerStateContextValue,
} from "./pdf-viewer/types";

export type { PdfViewportRect } from "./pdf-viewer/types";

export const PdfViewerStateContext = createContext<
  PdfViewerStateContextValue | undefined
>(undefined);
export const PdfViewerActionsContext = createContext<
  PdfViewerActionsContextValue | undefined
>(undefined);
const PdfViewerContext = createContext<PdfViewerContextType | undefined>(
  undefined,
);

export function PdfViewerProvider({ children }: { children: ReactNode }) {
  const viewerRef = useRef<PDFViewerRef | null>(null);
  const docManagerRef = useRef<DocumentManagerCapability | null>(null);
  const annotationRef = useRef<AnnotationCapability | null>(null);
  const annotationAutosaveRef =
    useRef<AnnotationAutosaveCapabilities | null>(null);
  const scrollRef = useRef<ScrollCapability | null>(null);
  const viewportRef = useRef<ViewportCapability | null>(null);
  const exportRef = useRef<ExportCapability | null>(null);
  const hydratedProjectRef = useRef<string | null>(null);
  const openingRef = useRef<Set<string>>(new Set());
  const bufferCacheRef = useRef<Map<string, ArrayBuffer>>(new Map());
  const fileCacheRef = useRef<Map<string, File>>(new Map());
  const documentManagerWaitersRef = useRef<
    Set<(docManager: DocumentManagerCapability | null) => void>
  >(new Set());

  const {
    apiUrl,
    projectId,
    projectDocuments,
    projectDocumentsLoaded,
    selectedDocumentIds,
    setSelectedDocumentIds,
    activateProject,
    createProject,
    getProjectOwnershipToken,
    isProjectOwnershipTokenCurrent,
    registerProjectTransitionResetHandler,
    refreshProjectDocuments,
  } = useProject();
  const searchParams = useSearchParams();
  const hasDocumentIdsQuery = searchParams.has("documentIds");
  const persistedWorkspace = useWorkspaceStateStore((state) =>
    projectId ? state.projects[projectId] : undefined,
  );
  const extractionSettings = useExtractionSettings();
  const { pendingSelection, setPendingSelection } = useSelection();

  const {
    clearDocumentCurrentPage,
    currentPageByDocument,
    handleDocumentPageChange,
    resetViewerDocuments,
    restoreDocumentPage,
    restorePendingDocumentPage,
    seedDocumentCurrentPage,
    setDocumentCurrentPage,
    setViewerState,
    currentPageByDocumentRef,
    viewerDocumentsRef,
    viewerStateRef,
    viewerState,
  } = useViewerDocuments({ scrollRef });
  const [isReady, setIsReady] = useState(false);
  const selectedDocumentIdsLengthRef = useRef(selectedDocumentIds.length);
  selectedDocumentIdsLengthRef.current = selectedDocumentIds.length;
  const projectDocumentsRef = useRef(projectDocuments);
  projectDocumentsRef.current = projectDocuments;

  const viewerKey = projectId || "no-project";

  const {
    chatAnchorsByDocument,
    clearChatAnchors,
    clearChatAnchorsForViewerDocument,
    refreshBackendDocumentChatAnchors,
    removeChatAnchorsForThread,
  } = useChatAnchors({ apiUrl, viewerDocumentsRef });

  const {
    clearDocumentHighlights,
    clearHighlightState,
    highlightOpenDocumentRegions,
    highlightRefs,
    restoreDocumentHighlights,
    setDocumentHighlightRefs,
  } = useTransientHighlights({ annotationRef, viewerDocumentsRef });

  const {
    clearAnnotationAutosaveState,
    clearAutosaveTimers,
    scheduleAnnotationAutosave,
  } = useAnnotationAutosave({
    annotationAutosaveRef,
    apiUrl,
    clearDocumentHighlights,
    highlightRefs,
    restoreDocumentHighlights,
    setViewerState,
    viewerState,
    viewerDocumentsRef,
  });

  const {
    cancelPendingSelectionRequests,
    clearPendingSelectionForDocument,
    syncPendingSelection,
  } = useSelectionResolution({
    apiUrl,
    clearDocumentHighlights,
    highlightOpenDocumentRegions,
    setPendingSelection,
    viewerDocumentsRef,
  });

  const { clearSubscriptions, onViewerReady, syncFromManager } =
    useViewerRegistry({
      annotationAutosaveRef,
      annotationRef,
      clearAnnotationAutosaveState,
      clearChatAnchorsForDocument: clearChatAnchorsForViewerDocument,
      clearDocumentCurrentPage,
      clearDocumentHighlights,
      clearPendingSelectionForDocument,
      docManagerRef,
      exportRef,
      hydratedProjectRef,
      projectId,
      restorePendingDocumentPage,
      scheduleAnnotationAutosave,
      scrollRef,
      seedDocumentCurrentPage,
      selectedDocumentIdsLengthRef,
      handleDocumentPageChange,
      setIsReady,
      setSelectedDocumentIds,
      setViewerState,
      syncPendingSelection,
      viewerDocumentsRef,
      viewportRef,
    });

  const resolveDocumentManagerWaiters = useCallback(
    (docManager: DocumentManagerCapability | null) => {
      const waiters = Array.from(documentManagerWaitersRef.current);
      documentManagerWaitersRef.current.clear();
      for (const resolve of waiters) {
        resolve(docManager);
      }
    },
    [],
  );

  const waitForDocumentManager = useCallback(() => {
    const docManager = docManagerRef.current;
    if (docManager) {
      return Promise.resolve(docManager);
    }

    return new Promise<DocumentManagerCapability | null>((resolve) => {
      documentManagerWaitersRef.current.add(resolve);
    });
  }, []);

  const handleViewerReady = useCallback(
    (registry: PluginRegistry) => {
      onViewerReady(registry);
      resolveDocumentManagerWaiters(docManagerRef.current);
    },
    [onViewerReady, resolveDocumentManagerWaiters],
  );

  const {
    activateDocument,
    closeDocument,
    isDocumentOpen,
    openBackendDocument,
    openDocument,
    openLocalDocument,
    retryUpload,
  } = useDocumentOpenActions({
    apiUrl,
    activateProject,
    bufferCacheRef,
    createProject,
    docManagerRef,
    extractionSettings,
    fileCacheRef,
    getProjectOwnershipToken,
    isProjectOwnershipTokenCurrent,
    openingRef,
    refreshBackendDocumentChatAnchors,
    refreshProjectDocuments,
    setSelectedDocumentIds,
    setViewerState,
    syncFromManager,
    viewerDocumentsRef,
    viewerStateRef,
    waitForDocumentManager,
  });

  useEffect(() => {
    if (process.env.NEXT_PUBLIC_E2E !== "1") return;

    const testWindow = window as typeof window & {
      __mathReaderReportDocumentPage?: (
        documentId: string,
        pageNumber: number,
      ) => void;
    };
    testWindow.__mathReaderReportDocumentPage = handleDocumentPageChange;

    return () => {
      delete testWindow.__mathReaderReportDocumentPage;
    };
  }, [handleDocumentPageChange]);

  const {
    getPageContentBounds,
    getPageRectContentPosition,
    subscribeToPdfViewportChanges,
  } = useViewerDocumentGeometry({ scrollRef, viewportRef });

  const { highlightBackendDocumentRegions } = useDocumentHighlightActions({
    annotationRef,
    clearDocumentHighlights,
    docManagerRef,
    openBackendDocument,
    projectDocumentsRef,
    scrollRef,
    setDocumentHighlightRefs,
    setViewerState,
    viewerDocumentsRef,
  });

  const resetProjectViewerState = useCallback(() => {
    clearSubscriptions();
    clearAutosaveTimers();
    docManagerRef.current = null;
    annotationAutosaveRef.current = null;
    exportRef.current = null;
    scrollRef.current = null;
    viewportRef.current = null;
    openingRef.current.clear();
    hydratedProjectRef.current = null;
    cancelPendingSelectionRequests();
    setPendingSelection(null);
    setIsReady(false);
    annotationRef.current = null;
    clearHighlightState();
    bufferCacheRef.current.clear();
    fileCacheRef.current.clear();
    clearChatAnchors();
    resetViewerDocuments();
  }, [
    cancelPendingSelectionRequests,
    clearAutosaveTimers,
    clearChatAnchors,
    clearHighlightState,
    clearSubscriptions,
    resetViewerDocuments,
    setPendingSelection,
  ]);

  useLayoutEffect(() => {
    return registerProjectTransitionResetHandler("viewerState", () => {
      resetProjectViewerState();
    });
  }, [registerProjectTransitionResetHandler, resetProjectViewerState]);

  useProjectDocumentHydration({
    activateDocument,
    hasDocumentIdsQuery,
    hydratedProjectRef,
    isReady,
    openDocument,
    persistedWorkspace,
    projectDocuments,
    projectDocumentsLoaded,
    projectId,
    restoreDocumentPage,
    selectedDocumentIds,
  });

  useWorkspacePersistence({
    currentPageByDocument,
    hydratedProjectRef,
    projectDocuments,
    projectId,
    viewerState,
  });

  useEffect(
    () => () => {
      clearSubscriptions();
      clearAutosaveTimers();
      resolveDocumentManagerWaiters(null);
    },
    [clearAutosaveTimers, clearSubscriptions, resolveDocumentManagerWaiters],
  );

  useEffect(() => {
    if (!pendingSelection) {
      return;
    }

    const identity = pendingSelection.identity;
    const isSelectionDocumentOpen =
      identity.type === "backend"
        ? !!openViewerDocumentIdForBackendId(
            viewerState,
            identity.backendDocumentId,
          )
        : viewerState.openDocumentIds.includes(identity.viewerDocumentId);
    if (!isSelectionDocumentOpen) {
      setPendingSelection(null);
    }
  }, [pendingSelection, setPendingSelection, viewerState]);

  const backendDocumentIdForViewerId = useCallback(
    (viewerDocumentId: string) =>
      selectBackendDocumentIdForViewerId(
        { documents: viewerDocumentsRef.current },
        viewerDocumentId,
      ),
    [viewerDocumentsRef],
  );

  const getCurrentPdfContext = useCallback(() => {
    const currentViewerState = viewerStateRef.current;
    const activeDocument = activeViewerDocumentSnapshot(currentViewerState);
    const activeDocumentId = currentViewerState.activeDocumentId;
    const currentPdfDocumentId =
      activeDocumentId !== null && isPersistableViewerDocument(activeDocument)
        ? selectBackendDocumentIdForViewerId(
            { documents: viewerDocumentsRef.current },
            activeDocumentId,
          )
        : null;
    const currentPdfPageNumber =
      activeDocumentId !== null
        ? (currentPageByDocumentRef.current[activeDocumentId] ?? null)
        : null;

    return {
      currentPdfName: activeDocument?.name ?? null,
      currentPdfDocumentId,
      currentPdfPage:
        currentPdfDocumentId && currentPdfPageNumber
          ? {
              document_id: currentPdfDocumentId,
              page_index: currentPdfPageNumber - 1,
              page_number: currentPdfPageNumber,
            }
          : null,
    };
  }, [currentPageByDocumentRef, viewerDocumentsRef, viewerStateRef]);

  const stateValue = useMemo<PdfViewerStateContextValue>(
    () => ({
      viewerKey,
      viewerRef,
      viewerState,
      currentPageByDocument,
      chatAnchorsByDocument,
      isReady,
    }),
    [
      chatAnchorsByDocument,
      currentPageByDocument,
      isReady,
      viewerKey,
      viewerState,
    ],
  );

  const actionsValue = useMemo<PdfViewerActionsContextValue>(
    () => ({
      onViewerReady: handleViewerReady,
      refreshBackendDocumentChatAnchors,
      removeChatAnchorsForThread,
      openDocument,
      openLocalDocument,
      retryUpload,
      activateDocument,
      closeDocument,
      isDocumentOpen,
      backendDocumentIdForViewerId,
      setDocumentCurrentPage,
      getPageRectContentPosition,
      getPageContentBounds,
      subscribeToPdfViewportChanges,
      highlightBackendDocumentRegions,
      clearDocumentHighlights,
      getCurrentPdfContext,
    }),
    [
      activateDocument,
      backendDocumentIdForViewerId,
      clearDocumentHighlights,
      closeDocument,
      getCurrentPdfContext,
      getPageContentBounds,
      getPageRectContentPosition,
      highlightBackendDocumentRegions,
      isDocumentOpen,
      handleViewerReady,
      openDocument,
      openLocalDocument,
      refreshBackendDocumentChatAnchors,
      removeChatAnchorsForThread,
      retryUpload,
      setDocumentCurrentPage,
      subscribeToPdfViewportChanges,
    ],
  );

  const value = useMemo(
    () => ({ ...stateValue, ...actionsValue }),
    [actionsValue, stateValue],
  );

  return (
    <PdfViewerStateContext.Provider value={stateValue}>
      <PdfViewerActionsContext.Provider value={actionsValue}>
        <PdfViewerContext.Provider value={value}>
          {children}
        </PdfViewerContext.Provider>
      </PdfViewerActionsContext.Provider>
    </PdfViewerStateContext.Provider>
  );
}

export function usePdfViewerState() {
  const context = useContext(PdfViewerStateContext);
  if (!context) {
    throw new Error(
      "usePdfViewerState must be used within a PdfViewerProvider",
    );
  }
  return context;
}

export function usePdfViewerActions() {
  const context = useContext(PdfViewerActionsContext);
  if (!context) {
    throw new Error(
      "usePdfViewerActions must be used within a PdfViewerProvider",
    );
  }
  return context;
}

export function usePdfViewer() {
  const context = useContext(PdfViewerContext);
  if (!context) {
    throw new Error("usePdfViewer must be used within a PdfViewerProvider");
  }
  return context;
}
