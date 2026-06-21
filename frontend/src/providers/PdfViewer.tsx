"use client";

import {
  createContext,
  useContext,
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
import { hasOpenViewerDocument } from "@/lib/pdf-viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { useProject, useSelection } from "@/providers/Project";
import type {
  AnnotationCapability,
  DocumentManagerCapability,
  ExportCapability,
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
import { useViewerReset } from "./pdf-viewer/use-viewer-reset";
import { useWorkspacePersistence } from "./pdf-viewer/use-workspace-persistence";
import type {
  LocalDocumentUploadCacheEntry,
  PdfViewerContextType,
} from "./pdf-viewer/types";

export type { PdfViewportRect } from "./pdf-viewer/types";

const PdfViewerContext = createContext<PdfViewerContextType | undefined>(
  undefined,
);

export function PdfViewerProvider({ children }: { children: ReactNode }) {
  const viewerRef = useRef<PDFViewerRef | null>(null);
  const docManagerRef = useRef<DocumentManagerCapability | null>(null);
  const annotationRef = useRef<AnnotationCapability | null>(null);
  const scrollRef = useRef<ScrollCapability | null>(null);
  const viewportRef = useRef<ViewportCapability | null>(null);
  const exportRef = useRef<ExportCapability | null>(null);
  const hydratedProjectRef = useRef<string | null>(null);
  const openingRef = useRef<Set<string>>(new Set());
  const idMapRef = useRef<Map<string, string>>(new Map());
  const bufferCacheRef = useRef<Map<string, ArrayBuffer>>(new Map());
  const uploadCacheRef = useRef<Map<string, LocalDocumentUploadCacheEntry>>(
    new Map(),
  );

  const {
    apiUrl,
    projectId,
    projectDocuments,
    projectDocumentsLoaded,
    selectedDocumentIds,
    setSelectedDocumentIds,
    createProject,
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
    viewerDocumentsRef,
    viewerState,
  } = useViewerDocuments({ scrollRef });
  const [isReady, setIsReady] = useState(false);

  const viewerKey = projectId || "no-project";

  const {
    chatAnchorsByDocument,
    clearChatAnchors,
    clearChatAnchorsForDocument,
    refreshDocumentChatAnchors,
    removeChatAnchorsForThread,
  } = useChatAnchors({ apiUrl, idMapRef });

  const {
    clearDocumentHighlights,
    clearHighlightState,
    highlightOpenDocumentRegions,
    highlightRefs,
    restoreDocumentHighlights,
    setDocumentHighlightRefs,
  } = useTransientHighlights({ annotationRef, idMapRef });

  const {
    clearAnnotationAutosaveState,
    clearAutosaveTimers,
    hasPendingAnnotationSave,
    scheduleAnnotationAutosave,
  } = useAnnotationAutosave({
    annotationRef,
    apiUrl,
    clearDocumentHighlights,
    exportRef,
    highlightRefs,
    idMapRef,
    restoreDocumentHighlights,
    setViewerState,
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
    idMapRef,
    setPendingSelection,
    viewerDocumentsRef,
  });

  const {
    clearSubscriptions,
    onViewerReady,
    syncFromManager,
    syncResolvedDocumentSelection,
  } = useViewerRegistry({
    annotationRef,
    clearAnnotationAutosaveState,
    clearChatAnchorsForDocument,
    clearDocumentCurrentPage,
    clearDocumentHighlights,
    clearPendingSelectionForDocument,
    docManagerRef,
    exportRef,
    hydratedProjectRef,
    idMapRef,
    projectId,
    restorePendingDocumentPage,
    scheduleAnnotationAutosave,
    scrollRef,
    seedDocumentCurrentPage,
    selectedDocumentIdsLength: selectedDocumentIds.length,
    handleDocumentPageChange,
    setIsReady,
    setSelectedDocumentIds,
    setViewerState,
    syncPendingSelection,
    viewportRef,
  });

  const {
    activateDocument,
    closeDocument,
    isDocumentOpen,
    openDocument,
    openLocalDocument,
    resolveDocumentId,
    retryUpload,
  } = useDocumentOpenActions({
    apiUrl,
    bufferCacheRef,
    createProject,
    docManagerRef,
    extractionSettings,
    hasPendingAnnotationSave,
    idMapRef,
    openingRef,
    projectId,
    refreshDocumentChatAnchors,
    refreshProjectDocuments,
    scheduleAnnotationAutosave,
    setSelectedDocumentIds,
    setViewerState,
    syncFromManager,
    syncResolvedDocumentSelection,
    uploadCacheRef,
    viewerOpenDocumentIds: viewerState.openDocumentIds,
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

  const { highlightDocumentRegions } = useDocumentHighlightActions({
    annotationRef,
    clearDocumentHighlights,
    docManagerRef,
    openDocument,
    projectDocuments,
    scrollRef,
    setDocumentHighlightRefs,
    setViewerState,
  });

  useViewerReset({
    annotationRef,
    bufferCacheRef,
    cancelPendingSelectionRequests,
    clearAutosaveTimers,
    clearChatAnchors,
    clearHighlightState,
    clearSubscriptions,
    docManagerRef,
    exportRef,
    hydratedProjectRef,
    idMapRef,
    openingRef,
    projectId,
    resetViewerDocuments,
    scrollRef,
    setIsReady,
    setPendingSelection,
    uploadCacheRef,
    viewportRef,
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
    projectDocuments,
    projectId,
    resolveDocumentId,
    viewerState,
  });

  useEffect(
    () => () => {
      clearSubscriptions();
      clearAutosaveTimers();
    },
    [clearAutosaveTimers, clearSubscriptions],
  );

  useEffect(() => {
    if (
      pendingSelection &&
      !hasOpenViewerDocument(
        viewerState.openDocumentIds,
        pendingSelection.document_id,
        idMapRef.current,
      )
    ) {
      setPendingSelection(null);
    }
  }, [pendingSelection, setPendingSelection, viewerState.openDocumentIds]);

  const value = useMemo(
    () => ({
      viewerKey,
      viewerRef,
      viewerState,
      currentPageByDocument,
      chatAnchorsByDocument,
      isReady,
      onViewerReady,
      refreshDocumentChatAnchors,
      removeChatAnchorsForThread,
      openDocument,
      openLocalDocument,
      retryUpload,
      activateDocument,
      closeDocument,
      isDocumentOpen,
      resolveDocumentId,
      setDocumentCurrentPage,
      getPageRectContentPosition,
      getPageContentBounds,
      subscribeToPdfViewportChanges,
      highlightDocumentRegions,
      clearDocumentHighlights,
    }),
    [
      activateDocument,
      chatAnchorsByDocument,
      clearDocumentHighlights,
      closeDocument,
      currentPageByDocument,
      getPageContentBounds,
      getPageRectContentPosition,
      highlightDocumentRegions,
      isDocumentOpen,
      isReady,
      onViewerReady,
      openDocument,
      openLocalDocument,
      refreshDocumentChatAnchors,
      removeChatAnchorsForThread,
      retryUpload,
      resolveDocumentId,
      setDocumentCurrentPage,
      subscribeToPdfViewportChanges,
      viewerKey,
      viewerState,
    ],
  );

  return (
    <PdfViewerContext.Provider value={value}>
      {children}
    </PdfViewerContext.Provider>
  );
}

export function usePdfViewer() {
  const context = useContext(PdfViewerContext);
  if (!context) {
    throw new Error("usePdfViewer must be used within a PdfViewerProvider");
  }
  return context;
}
