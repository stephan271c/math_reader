"use client";

import { useCallback, useRef, type ReactNode } from "react";

import { useProject } from "@/providers/Project";
import { useSelection } from "@/providers/selection";
import { EmbedPdfViewerMountProvider } from "@/sections/pdf-viewer/adapter/embedpdf-viewer-mount";
import { useEmbedPdfAdapter } from "@/sections/pdf-viewer/adapter/use-embedpdf-adapter";
import type {
  PdfAnnotationEvent,
  PdfSelectionChange,
} from "@/sections/pdf-viewer/adapter/types";
import { usePdfViewerAnnotationController } from "@/sections/pdf-viewer/annotations/use-pdf-viewer-annotation-controller";
import { PdfCurrentProvider } from "@/sections/pdf-viewer/pdf-current-context";
import { usePdfCurrentContextController } from "@/sections/pdf-viewer/pdf-current-context-controller";
import { PdfViewerCompatibilityProvider } from "@/sections/pdf-viewer/PdfViewerContext";
import { usePdfViewerDocumentController } from "@/sections/pdf-viewer/pdf-viewer-document-controller";
import { PdfViewerDocumentProvider } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerGeometryController } from "@/sections/pdf-viewer/pdf-viewer-geometry-controller";
import { PdfViewerGeometryProvider } from "@/sections/pdf-viewer/pdf-viewer-geometry-context";
import { PdfViewerHighlightProvider } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { PdfViewerUploadProvider } from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import { usePdfViewerHighlightController } from "@/sections/pdf-viewer/highlights/use-pdf-viewer-highlight-controller";
import { usePdfViewerSelectionController } from "@/sections/pdf-viewer/selection/use-pdf-viewer-selection-controller";
import { usePdfViewerUploadController } from "@/sections/pdf-viewer/upload/use-pdf-viewer-upload-controller";
import { usePdfViewerWorkspaceController } from "@/sections/pdf-viewer/workspace/use-pdf-viewer-workspace-controller";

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

  const documentFacade = usePdfViewerDocumentController({
    actions: pdfAdapter.actions,
    setDocumentCurrentPage: pdfAdapter.setDocumentCurrentPage,
    state: pdfAdapter.state,
  });
  const uploadController = usePdfViewerUploadController({
    apiUrl,
    ensureProjectByName,
    getViewerState: pdfAdapter.selectors.getViewerState,
    openLocalBuffer: pdfAdapter.actions.openLocalBuffer,
    projectId,
    viewerState: documentFacade.viewerState,
  });
  const highlightController = usePdfViewerHighlightController({
    citationHighlightPort: pdfAdapter.citationHighlightPort,
    getViewerDocuments: pdfAdapter.selectors.getViewerDocuments,
    getViewerState: pdfAdapter.selectors.getViewerState,
    localUploadBackendDocumentIdsRef:
      uploadController.localUploadBackendDocumentIdsRef,
    openBackendDocument: pdfAdapter.actions.openBackendDocument,
    projectDocuments,
    transientAnnotationPort: pdfAdapter.transientAnnotationPort,
    viewerState: documentFacade.viewerState,
  });

  usePdfViewerAnnotationController({
    annotationAutosavePort: pdfAdapter.annotationAutosavePort,
    apiUrl,
    clearDocumentHighlights: highlightController.clearDocumentHighlights,
    getViewerDocuments: pdfAdapter.selectors.getViewerDocuments,
    handleAnnotationEventRef,
    highlightRefs: highlightController.highlightRefs,
    localUploadBackendDocumentIdsRef:
      uploadController.localUploadBackendDocumentIdsRef,
    restoreDocumentHighlights: highlightController.restoreDocumentHighlights,
    viewerState: documentFacade.viewerState,
  });
  usePdfViewerSelectionController({
    apiUrl,
    clearDocumentHighlights: highlightController.clearDocumentHighlights,
    clearPendingSelectionForDocument,
    getViewerDocuments: pdfAdapter.selectors.getViewerDocuments,
    highlightOpenDocumentRegions:
      highlightController.highlightOpenDocumentRegions,
    localUploadBackendDocumentIdsRef:
      uploadController.localUploadBackendDocumentIdsRef,
    setPendingSelection,
    syncPendingSelectionRef,
    viewerState: documentFacade.viewerState,
  });
  usePdfViewerWorkspaceController({
    activateDocument: documentFacade.activateDocument,
    clearPendingSelection,
    currentPageByDocument: documentFacade.currentPageByDocument,
    hydrationScopeKey: `${apiUrl}:${projectId}`,
    isReady: documentFacade.isReady,
    localUploadBackendDocumentIds:
      uploadController.localUploadBackendDocumentIds,
    openDocument: documentFacade.openDocument,
    pendingSelection,
    projectDocuments,
    projectDocumentsLoaded,
    projectId,
    selectedDocumentIds,
    setSelectedDocumentIds,
    viewerState: documentFacade.viewerState,
  });

  const currentPdfFacade = usePdfCurrentContextController({
    getCurrentPageByDocument: pdfAdapter.selectors.getCurrentPageByDocument,
    getViewerDocuments: pdfAdapter.selectors.getViewerDocuments,
    getViewerState: pdfAdapter.selectors.getViewerState,
    localUploadBackendDocumentIdsRef:
      uploadController.localUploadBackendDocumentIdsRef,
  });
  const geometryFacade = usePdfViewerGeometryController({
    activeViewerDocumentId: documentFacade.viewerState.activeDocumentId,
    getViewerDocuments: pdfAdapter.selectors.getViewerDocuments,
    geometry: pdfAdapter.geometry,
    localUploadBackendDocumentIdsRef:
      uploadController.localUploadBackendDocumentIdsRef,
  });

  return (
    <EmbedPdfViewerMountProvider
      controls={pdfAdapter.viewerMount}
      projectId={projectId}
    >
      <PdfViewerDocumentProvider value={documentFacade}>
        <PdfViewerUploadProvider value={uploadController.facade}>
          <PdfViewerHighlightProvider value={highlightController.facade}>
            <PdfViewerGeometryProvider value={geometryFacade}>
              <PdfCurrentProvider value={currentPdfFacade}>
                <PdfViewerCompatibilityProvider>
                  {children}
                </PdfViewerCompatibilityProvider>
              </PdfCurrentProvider>
            </PdfViewerGeometryProvider>
          </PdfViewerHighlightProvider>
        </PdfViewerUploadProvider>
      </PdfViewerDocumentProvider>
    </EmbedPdfViewerMountProvider>
  );
}
