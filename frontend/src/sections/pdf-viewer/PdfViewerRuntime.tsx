"use client";

import {
  useCallback,
  useMemo,
  useRef,
  type ReactNode,
} from "react";

import {
  activeViewerDocumentSnapshot,
  backendDocumentIdForViewerId as selectBackendDocumentIdForViewerId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { useProject } from "@/providers/Project";
import { useSelection } from "@/providers/selection";
import { useEmbedPdfAdapter } from "@/sections/pdf-viewer/adapter/use-embedpdf-adapter";
import type {
  PdfAnnotationEvent,
  PdfSelectionChange,
} from "@/sections/pdf-viewer/adapter/types";
import { useAnnotationAutosave } from "@/sections/pdf-viewer/annotations/use-annotation-autosave";
import { ensureBackendDocumentOpen as ensureBackendDocumentOpenById } from "@/sections/pdf-viewer/highlights/ensure-backend-document-open";
import { useDocumentHighlightActions } from "@/sections/pdf-viewer/highlights/use-document-highlight-actions";
import { useTransientHighlights } from "@/sections/pdf-viewer/highlights/use-transient-highlights";
import { usePendingSelectionDocumentCleanup } from "@/sections/pdf-viewer/selection/use-pending-selection-document-cleanup";
import { useSelectionResolution } from "@/sections/pdf-viewer/selection/use-selection-resolution";
import {
  useLocalUploadActionsRuntime,
  useLocalUploadDraftRuntime,
} from "@/sections/pdf-viewer/upload/use-local-upload-runtime";
import { usePdfWorkspaceSync } from "@/sections/pdf-viewer/workspace/use-pdf-workspace-sync";
import type {
  PdfViewerActionsContextValue,
  PdfViewerStateContextValue,
} from "@/providers/pdf-viewer/types";
import { PdfViewerContextProvider } from "./PdfViewerContext";

export function PdfViewerProvider({ children }: { children: ReactNode }) {
  const {
    apiUrl,
    projectId,
    projectDocuments,
    projectDocumentsLoaded,
    selectedDocumentIds,
    setSelectedDocumentIds,
    ensureProjectByName,
  } = useProject();
  const {
    clearPendingSelection,
    clearPendingSelectionForDocument,
    pendingSelection,
    setPendingSelection,
  } = useSelection();
  const handleAnnotationEventRef = useRef<
    (event: PdfAnnotationEvent, fallbackDocumentId?: string | null) => void
  >(() => undefined);
  const syncPendingSelectionRef = useRef<
    (change: PdfSelectionChange) => Promise<void>
  >(async () => undefined);
  const projectDocumentsRef = useRef(projectDocuments);
  projectDocumentsRef.current = projectDocuments;
  const handleAdapterAnnotationEvent = useCallback(
    (event: PdfAnnotationEvent, fallbackDocumentId?: string | null) => {
      handleAnnotationEventRef.current(event, fallbackDocumentId);
    },
    [],
  );
  const syncAdapterPendingSelection = useCallback(
    (change: PdfSelectionChange) => syncPendingSelectionRef.current(change),
    [],
  );

  const pdfAdapter = useEmbedPdfAdapter({
    apiUrl,
    handleAnnotationEvent: handleAdapterAnnotationEvent,
    projectId,
    syncPendingSelection: syncAdapterPendingSelection,
  });
  const {
    annotationAutosavePort,
    actions: {
      activateDocument,
      closeDocument,
      isDocumentOpen,
      openBackendDocument,
      openDocument,
      openLocalBuffer,
    },
    citationHighlightPort,
    geometry: {
      getPageContentBounds,
      getPageRectContentPosition,
      subscribeToPdfViewportChanges,
    },
    onViewerReady,
    selectors,
    setDocumentCurrentPage,
    state: adapterState,
    transientAnnotationPort,
    viewerRef,
  } = pdfAdapter;
  const viewerState = useMemo<ViewerState>(
    () => ({
      activeDocumentId: adapterState.activeViewerDocumentId,
      documents: adapterState.openDocuments,
      openDocumentIds: adapterState.openViewerDocumentIds,
    }),
    [adapterState],
  );
  const currentPageByDocument = adapterState.pageByViewerDocumentId;
  const isReady = adapterState.isReady;
  const viewerKey = projectId || "no-project";
  const uploadDrafts = useLocalUploadDraftRuntime({
    apiUrl,
    projectId,
    viewerState,
  });
  const {
    localUploadBackendDocumentIds,
    localUploadBackendDocumentIdsRef,
    localUploadListStateByTempId,
  } = uploadDrafts;

  const {
    clearDocumentHighlights,
    highlightOpenDocumentRegions,
    highlightRefs,
    restoreDocumentHighlights,
    setDocumentHighlightRefs,
  } = useTransientHighlights({
    annotationPort: transientAnnotationPort,
    getViewerDocuments: selectors.getViewerDocuments,
    localUploadBackendDocumentIdsRef,
    viewerState,
  });

  const { handleAnnotationEvent } = useAnnotationAutosave({
    annotationAutosavePort,
    apiUrl,
    clearDocumentHighlights,
    getViewerDocuments: selectors.getViewerDocuments,
    highlightRefs,
    localUploadBackendDocumentIdsRef,
    restoreDocumentHighlights,
    viewerState,
  });
  handleAnnotationEventRef.current = handleAnnotationEvent;

  const { syncPendingSelection } = useSelectionResolution({
    apiUrl,
    clearPendingSelectionForDocument,
    clearDocumentHighlights,
    highlightOpenDocumentRegions,
    localUploadBackendDocumentIdsRef,
    setPendingSelection,
    getViewerDocuments: selectors.getViewerDocuments,
    viewerState,
  });
  syncPendingSelectionRef.current = syncPendingSelection;

  const { openLocalDocument, retryUpload } = useLocalUploadActionsRuntime({
    apiUrl,
    ensureProjectByName,
    getViewerState: selectors.getViewerState,
    openLocalBuffer,
    projectId,
    uploadDrafts,
  });

  const ensureBackendDocumentOpen = useCallback(
    (backendDocumentId: string) =>
      ensureBackendDocumentOpenById({
        backendDocumentId,
        getViewerState: selectors.getViewerState,
        lookup: {
          localUploadBackendDocumentIds:
            localUploadBackendDocumentIdsRef.current,
        },
        openBackendDocument,
        projectDocuments: projectDocumentsRef.current,
      }),
    [
      selectors.getViewerState,
      localUploadBackendDocumentIdsRef,
      openBackendDocument,
      projectDocumentsRef,
    ],
  );

  const getHighlightViewerBackendLookup = useCallback(
    () => ({
      localUploadBackendDocumentIds: localUploadBackendDocumentIdsRef.current,
    }),
    [localUploadBackendDocumentIdsRef],
  );
  const getHighlightViewerState = useCallback(
    () => selectors.getViewerState(),
    [selectors],
  );

  const { highlightBackendDocumentRegions } = useDocumentHighlightActions({
    adapter: citationHighlightPort,
    clearDocumentHighlights,
    ensureBackendDocumentOpen,
    getViewerBackendLookup: getHighlightViewerBackendLookup,
    getViewerState: getHighlightViewerState,
    setDocumentHighlightRefs,
  });

  usePdfWorkspaceSync({
    activateDocument,
    currentPageByDocument,
    hydrationScopeKey: `${apiUrl}:${projectId}`,
    isReady,
    localUploadBackendDocumentIds,
    openDocument,
    projectDocuments,
    projectDocumentsLoaded,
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
        { documents: selectors.getViewerDocuments() },
        viewerDocumentId,
        {
          localUploadBackendDocumentIds:
            localUploadBackendDocumentIdsRef.current,
        },
      ),
    [localUploadBackendDocumentIdsRef, selectors],
  );

  const getCurrentPdfContext = useCallback(() => {
    const currentViewerState = selectors.getViewerState();
    const activeDocument = activeViewerDocumentSnapshot(currentViewerState);
    const activeDocumentId = currentViewerState.activeDocumentId;
    const currentPdfDocumentId =
      activeDocumentId !== null && activeDocument
        ? selectBackendDocumentIdForViewerId(
            { documents: selectors.getViewerDocuments() },
            activeDocumentId,
            {
              localUploadBackendDocumentIds:
                localUploadBackendDocumentIdsRef.current,
            },
          )
        : null;
    const currentPdfPageNumber =
      activeDocumentId !== null
        ? (selectors.getCurrentPageByDocument()[activeDocumentId] ?? null)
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
    localUploadBackendDocumentIdsRef,
    selectors,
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

  return (
    <PdfViewerContextProvider
      actionsValue={actionsValue}
      stateValue={stateValue}
    >
      {children}
    </PdfViewerContextProvider>
  );
}
