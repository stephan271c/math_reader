"use client";

import {
  createContext,
  use,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  type ReactNode,
} from "react";
import { useSearchParams } from "next/navigation";

import { useExtractionSettings } from "@/hooks/use-extraction-settings";
import {
  activeViewerDocumentSnapshot,
  backendDocumentIdForViewerId as selectBackendDocumentIdForViewerId,
} from "@/lib/pdf-viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { useProject } from "@/providers/Project";
import { useSelection } from "@/providers/selection";
import { useLocalUploadActions } from "@/sections/pdf-viewer/upload/use-local-upload-actions";
import { useLocalUploadAdapter } from "@/sections/pdf-viewer/upload/use-local-upload-adapter";
import {
  useLocalUploadDraftCleanup,
  useLocalUploadDrafts,
} from "@/sections/pdf-viewer/upload/use-local-upload-drafts";
import { useLocalUploadListState } from "@/sections/pdf-viewer/upload/use-local-upload-list-state";
import { useUploadTargetProject } from "@/sections/pdf-viewer/upload/use-upload-target-project";
import {
  useEmbedPdfAdapter,
  useEmbedPdfAdapterRuntime,
} from "@/sections/pdf-viewer/adapter/use-embedpdf-adapter";
import { useAnnotationAutosave } from "@/sections/pdf-viewer/annotations/use-annotation-autosave";
import { ensureBackendDocumentOpen as ensureBackendDocumentOpenById } from "./pdf-viewer/backend-document-open";
import { useDocumentHighlightActions } from "./pdf-viewer/use-document-highlight-actions";
import { usePendingSelectionDocumentCleanup } from "./pdf-viewer/use-pending-selection-document-cleanup";
import { useProjectDocumentHydration } from "./pdf-viewer/use-project-document-hydration";
import { useSelectedDocumentIdsSync } from "./pdf-viewer/use-selected-document-ids-sync";
import { useSelectionResolution } from "./pdf-viewer/use-selection-resolution";
import { useTransientHighlights } from "./pdf-viewer/use-transient-highlights";
import { useViewerDocumentGeometry } from "./pdf-viewer/use-viewer-document-geometry";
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
  const adapterRuntime = useEmbedPdfAdapterRuntime();
  const {
    annotationAutosaveRef,
    annotationRef,
    currentPageByDocument,
    currentPageByDocumentRef,
    docManagerRef,
    handleDocumentPageChange,
    hydratedProjectRef,
    isReady,
    restoreDocumentPage,
    scrollRef,
    setAdapterActiveDocument,
    setDocumentCurrentPage,
    viewerDocumentsRef,
    viewerRef,
    viewerState,
    viewerStateRef,
    viewportRef,
  } = adapterRuntime;
  const {
    apiUrl,
    projectId,
    projectDocuments,
    projectDocumentsLoaded,
    selectedDocumentIds,
    setSelectedDocumentIds,
    ensureProjectByName,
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
  const localUploadListStateByTempId = useLocalUploadListState({
    apiUrl,
    localUploadDraftsByTempId,
    viewerState,
  });
  const projectDocumentsRef = useRef(projectDocuments);
  projectDocumentsRef.current = projectDocuments;

  const viewerKey = projectId || "no-project";

  const {
    clearDocumentHighlights,
    highlightOpenDocumentRegions,
    highlightRefs,
    restoreDocumentHighlights,
    setDocumentHighlightRefs,
  } = useTransientHighlights({
    annotationRef,
    localUploadBackendDocumentIdsRef,
    viewerState,
    viewerDocumentsRef,
  });

  const { scheduleAnnotationAutosave } = useAnnotationAutosave({
    annotationAutosaveRef,
    apiUrl,
    clearDocumentHighlights,
    highlightRefs,
    localUploadBackendDocumentIdsRef,
    restoreDocumentHighlights,
    viewerState,
    viewerDocumentsRef,
  });

  const { syncPendingSelection } = useSelectionResolution({
    apiUrl,
    clearPendingSelectionForDocument,
    clearDocumentHighlights,
    highlightOpenDocumentRegions,
    localUploadBackendDocumentIdsRef,
    setPendingSelection,
    viewerState,
    viewerDocumentsRef,
  });

  const pdfAdapter = useEmbedPdfAdapter(adapterRuntime, {
    apiUrl,
    projectId,
    scheduleAnnotationAutosave,
    syncPendingSelection,
  });
  const {
    activateDocument,
    closeDocument,
    isDocumentOpen,
    openBackendDocument,
    openDocument,
    openLocalBuffer,
  } = pdfAdapter.actions;
  const { onViewerReady } = pdfAdapter;

  const getUploadProjectId = useUploadTargetProject({
    apiUrl,
    ensureProjectByName,
    projectId,
  });

  const localUploadAdapter = useLocalUploadAdapter({
    openLocalBuffer,
    viewerStateRef,
  });

  const { openLocalDocument, retryUpload } = useLocalUploadActions({
    adapter: localUploadAdapter,
    apiUrl,
    extractionSettings,
    forgetLocalUploadDraft,
    getUploadProjectId,
    localUploadDraftsRef,
    rememberLocalUploadDraft,
    setSelectedDocumentIds,
    updateLocalUploadDraft,
  });

  const ensureBackendDocumentOpen = useCallback(
    (backendDocumentId: string) =>
      ensureBackendDocumentOpenById({
        backendDocumentId,
        getViewerState: () => viewerStateRef.current,
        lookup: {
          localUploadBackendDocumentIds: localUploadBackendDocumentIdsRef.current,
        },
        openBackendDocument,
        projectDocuments: projectDocumentsRef.current,
      }),
    [
      localUploadBackendDocumentIdsRef,
      openBackendDocument,
      projectDocumentsRef,
      viewerStateRef,
    ],
  );

  useLocalUploadDraftCleanup({
    apiUrl,
    clearAllLocalUploadDrafts,
    forgetLocalUploadDraft,
    localUploadDraftsByTempId,
    openViewerDocumentIds: viewerState.openDocumentIds,
    projectId,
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
    ensureBackendDocumentOpen,
    scrollRef,
    setAdapterActiveDocument,
    setDocumentHighlightRefs,
  });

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
    localUploadBackendDocumentIds,
    projectDocuments,
    projectId,
    viewerState,
  });

  useSelectedDocumentIdsSync({
    hydratedProjectRef,
    localUploadBackendDocumentIds,
    projectId,
    selectedDocumentIds,
    setSelectedDocumentIds,
    viewerState,
  });

  usePendingSelectionDocumentCleanup({
    clearPendingSelection,
    localUploadBackendDocumentIds,
    pendingSelection,
    viewerState,
  });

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
      onViewerReady,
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
      onViewerReady,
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
