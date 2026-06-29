"use client";

import {
  createContext,
  use,
  useCallback,
  useEffect,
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
  openViewerDocumentIdForBackendId,
} from "@/lib/pdf-viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { useProject } from "@/providers/Project";
import { useSelection } from "@/providers/selection";
import { useLocalUploadActions } from "@/sections/pdf-viewer/upload/use-local-upload-actions";
import { useLocalUploadAdapter } from "@/sections/pdf-viewer/upload/use-local-upload-adapter";
import { useLocalUploadDrafts } from "@/sections/pdf-viewer/upload/use-local-upload-drafts";
import { useLocalUploadListState } from "@/sections/pdf-viewer/upload/use-local-upload-list-state";
import type {
  AnnotationAutosaveCapabilities,
  AnnotationCapability,
  DocumentManagerCapability,
  ExportCapability,
  PluginRegistry,
} from "./pdf-viewer/embedpdf-capabilities";
import { useAnnotationAutosave } from "./pdf-viewer/use-annotation-autosave";
import { useBackendDocumentOpen } from "./pdf-viewer/use-backend-document-open";
import { useDocumentHighlightActions } from "./pdf-viewer/use-document-highlight-actions";
import { useEnsureUploadProject } from "./pdf-viewer/use-ensure-upload-project";
import { useProjectDocumentHydration } from "./pdf-viewer/use-project-document-hydration";
import { useSelectionResolution } from "./pdf-viewer/use-selection-resolution";
import { useTransientHighlights } from "./pdf-viewer/use-transient-highlights";
import { useViewerDocumentControls } from "./pdf-viewer/use-viewer-document-controls";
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
  const annotationAutosaveRef = useRef<AnnotationAutosaveCapabilities | null>(
    null,
  );
  const scrollRef = useRef<ScrollCapability | null>(null);
  const viewportRef = useRef<ViewportCapability | null>(null);
  const exportRef = useRef<ExportCapability | null>(null);
  const hydratedProjectRef = useRef<string | null>(null);
  const adapterGenerationRef = useRef(0);
  const bufferCacheRef = useRef<Map<string, ArrayBuffer>>(new Map());
  const documentManagerWaitersRef = useRef<
    Set<(docManager: DocumentManagerCapability | null) => void>
  >(new Set());

  const {
    apiUrl,
    projectId,
    projectDocuments,
    projectDocumentsLoaded,
    projectScope,
    selectedDocumentIds,
    setSelectedDocumentIds,
    activateProject,
    createProjectWithoutActivation,
    getCurrentProjectScope,
  } = useProject();
  const searchParams = useSearchParams();
  const hasDocumentIdsQuery = searchParams.has("documentIds");
  const persistedWorkspace = useWorkspaceStateStore((state) =>
    projectId ? state.projects[projectId] : undefined,
  );
  const {
    clearAllLocalUploadDrafts,
    forgetLocalUploadDraft,
    localUploadBackendDocumentIds,
    localUploadDraftsByTempId,
    localUploadDraftsRef,
    rememberLocalUploadDraft,
    updateLocalUploadDraft,
  } = useLocalUploadDrafts();
  const localUploadBackendDocumentIdsRef = useRef(
    localUploadBackendDocumentIds,
  );
  localUploadBackendDocumentIdsRef.current = localUploadBackendDocumentIds;
  const extractionSettings = useExtractionSettings();
  const {
    clearPendingSelection,
    clearPendingSelectionForDocument,
    pendingSelection,
    setPendingSelection,
  } = useSelection();

  const {
    adapterHasDocument,
    clearDocumentPageRestoreRuntime,
    currentPageByDocument,
    handleDocumentPageChange,
    openLocalPreviewDocument,
    openAdapterDocumentSnapshot,
    removeClosedViewerDocument,
    commitAdapterViewerState,
    resetViewerDocuments,
    restoreDocumentPage,
    restorePendingDocumentPage,
    seedDocumentCurrentPage,
    setAdapterActiveDocument,
    setDocumentCurrentPage,
    upsertAdapterLoadSnapshot,
    upsertAdapterDocumentSnapshot,
    currentPageByDocumentRef,
    viewerDocumentsRef,
    viewerStateRef,
    viewerState,
  } = useViewerDocuments({ scrollRef });
  const localUploadListStateByTempId = useLocalUploadListState({
    apiUrl,
    localUploadDraftsByTempId,
    viewerState,
  });
  const [isReady, setIsReady] = useState(false);
  const selectedDocumentIdsLengthRef = useRef(selectedDocumentIds.length);
  selectedDocumentIdsLengthRef.current = selectedDocumentIds.length;
  const projectDocumentsRef = useRef(projectDocuments);
  projectDocumentsRef.current = projectDocuments;

  const viewerKey = projectId || "no-project";

  const {
    clearDocumentHighlights,
    clearHighlightState,
    highlightOpenDocumentRegions,
    highlightRefs,
    restoreDocumentHighlights,
    setDocumentHighlightRefs,
  } = useTransientHighlights({
    annotationRef,
    localUploadBackendDocumentIdsRef,
    viewerDocumentsRef,
  });

  const {
    clearAnnotationAutosaveState,
    clearAutosaveTimers,
    scheduleAnnotationAutosave,
  } = useAnnotationAutosave({
    annotationAutosaveRef,
    apiUrl,
    clearDocumentHighlights,
    highlightRefs,
    localUploadBackendDocumentIdsRef,
    restoreDocumentHighlights,
    viewerState,
    viewerDocumentsRef,
  });

  const {
    cancelPendingSelectionRequestForDocument,
    cancelPendingSelectionRequests,
    syncPendingSelection,
  } = useSelectionResolution({
    apiUrl,
    clearPendingSelectionForDocument,
    clearDocumentHighlights,
    highlightOpenDocumentRegions,
    localUploadBackendDocumentIdsRef,
    setPendingSelection,
    viewerDocumentsRef,
  });

  const clearLocalUploadForDocument = useCallback(
    (identity: { viewerDocumentId: string }) => {
      forgetLocalUploadDraft(identity.viewerDocumentId);
      bufferCacheRef.current.delete(identity.viewerDocumentId);
    },
    [forgetLocalUploadDraft],
  );

  const {
    clearSubscriptions,
    closeViewerDocument,
    onViewerReady,
    syncFromManager,
  } = useViewerRegistry({
    annotationAutosaveRef,
    annotationRef,
    clearAnnotationAutosaveState,
    clearDocumentPageRestoreRuntime,
    clearDocumentHighlights,
    clearLocalUploadForDocument,
    clearPendingSelectionForDocument,
    cancelPendingSelectionRequestForDocument,
    docManagerRef,
    exportRef,
    hydratedProjectRef,
    projectId,
    restorePendingDocumentPage,
    scheduleAnnotationAutosave,
    scrollRef,
    seedDocumentCurrentPage,
    selectedDocumentIdsLengthRef,
    localUploadBackendDocumentIdsRef,
    handleDocumentPageChange,
    setIsReady,
    setSelectedDocumentIds,
    syncPendingSelection,
    removeClosedViewerDocument,
    commitAdapterViewerState,
    upsertAdapterLoadSnapshot,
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

  const getAdapterGeneration = useCallback(
    () => adapterGenerationRef.current,
    [],
  );
  const isAdapterGenerationCurrent = useCallback(
    (generation: number) => adapterGenerationRef.current === generation,
    [],
  );
  const { openBackendDocument, openDocument } = useBackendDocumentOpen({
    apiUrl,
    docManagerRef,
    getAdapterGeneration,
    isAdapterGenerationCurrent,
    syncFromManager,
  });

  const ensureUploadProject = useEnsureUploadProject({
    activateProject,
    createProjectWithoutActivation,
    docManagerRef,
    getCurrentProjectScope,
    projectScope,
    waitForDocumentManager,
  });

  const localUploadAdapter = useLocalUploadAdapter({
    bufferCacheRef,
    docManagerRef,
    getAdapterGeneration,
    hasPreview: adapterHasDocument,
    isAdapterGenerationCurrent,
    openLocalPreviewDocument,
    removeClosedViewerDocument,
    syncFromManager,
    viewerDocumentsRef,
  });

  const { openLocalDocument, retryUpload } = useLocalUploadActions({
    adapter: localUploadAdapter,
    apiUrl,
    ensureUploadProject,
    extractionSettings,
    forgetLocalUploadDraft,
    localUploadDraftsRef,
    rememberLocalUploadDraft,
    setSelectedDocumentIds,
    updateLocalUploadDraft,
  });

  const { activateDocument, closeDocument, isDocumentOpen } =
    useViewerDocumentControls({
      bufferCacheRef,
      closeViewerDocument,
      docManagerRef,
      setAdapterActiveDocument,
      syncFromManager,
      viewerStateRef,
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
    localUploadBackendDocumentIdsRef,
    openBackendDocument,
    projectDocumentsRef,
    scrollRef,
    setAdapterActiveDocument,
    setDocumentHighlightRefs,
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
    hydratedProjectRef.current = null;
    cancelPendingSelectionRequests();
    clearPendingSelection();
    setIsReady(false);
    annotationRef.current = null;
    clearHighlightState();
    bufferCacheRef.current.clear();
    clearAllLocalUploadDrafts();
    resetViewerDocuments();
  }, [
    cancelPendingSelectionRequests,
    clearAllLocalUploadDrafts,
    clearAutosaveTimers,
    clearHighlightState,
    clearPendingSelection,
    clearSubscriptions,
    resetViewerDocuments,
  ]);

  useEffect(() => {
    adapterGenerationRef.current += 1;
    resetProjectViewerState();
  }, [apiUrl, projectId, resetProjectViewerState]);

  useProjectDocumentHydration({
    activateDocument,
    getAdapterGeneration,
    hasDocumentIdsQuery,
    hydratedProjectRef,
    isAdapterGenerationCurrent,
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
    localUploadBackendDocumentIds,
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
            { localUploadBackendDocumentIds },
          )
        : viewerState.openDocumentIds.includes(identity.viewerDocumentId);
    if (!isSelectionDocumentOpen) {
      clearPendingSelection();
    }
  }, [
    clearPendingSelection,
    localUploadBackendDocumentIds,
    pendingSelection,
    viewerState,
  ]);

  const backendDocumentIdForViewerId = useCallback(
    (viewerDocumentId: string) =>
      selectBackendDocumentIdForViewerId(
        { documents: viewerDocumentsRef.current },
        viewerDocumentId,
        {
          localUploadBackendDocumentIds:
            localUploadBackendDocumentIdsRef.current,
        },
      ),
    [localUploadBackendDocumentIdsRef, viewerDocumentsRef],
  );

  const getCurrentPdfContext = useCallback(() => {
    const currentViewerState = viewerStateRef.current;
    const activeDocument = activeViewerDocumentSnapshot(currentViewerState);
    const activeDocumentId = currentViewerState.activeDocumentId;
    const currentPdfDocumentId =
      activeDocumentId !== null && activeDocument
        ? selectBackendDocumentIdForViewerId(
            { documents: viewerDocumentsRef.current },
            activeDocumentId,
            {
              localUploadBackendDocumentIds:
                localUploadBackendDocumentIdsRef.current,
            },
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
  }, [
    currentPageByDocumentRef,
    localUploadBackendDocumentIdsRef,
    viewerDocumentsRef,
    viewerStateRef,
  ]);

  const stateValue = useMemo<PdfViewerStateContextValue>(
    () => ({
      viewerKey,
      viewerRef,
      viewerState,
      currentPageByDocument,
      isReady,
      localUploadListStateByTempId,
    }),
    [
      currentPageByDocument,
      isReady,
      localUploadListStateByTempId,
      viewerKey,
      viewerState,
    ],
  );

  const actionsValue = useMemo<PdfViewerActionsContextValue>(
    () => ({
      onViewerReady: handleViewerReady,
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
  const context = use(PdfViewerStateContext);
  if (!context) {
    throw new Error(
      "usePdfViewerState must be used within a PdfViewerProvider",
    );
  }
  return context;
}

export function usePdfViewerActions() {
  const context = use(PdfViewerActionsContext);
  if (!context) {
    throw new Error(
      "usePdfViewerActions must be used within a PdfViewerProvider",
    );
  }
  return context;
}

export function usePdfViewer() {
  const context = use(PdfViewerContext);
  if (!context) {
    throw new Error("usePdfViewer must be used within a PdfViewerProvider");
  }
  return context;
}
