"use client";

import { useCallback, useMemo, useRef, type ReactNode } from "react";

import { useActiveProject } from "@/hooks/use-active-project";
import { useProjectActions } from "@/hooks/use-project-actions";
import { useProjectDocuments } from "@/hooks/use-server-state";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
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
import { usePdfViewerDocumentController } from "@/sections/pdf-viewer/pdf-viewer-document-controller";
import { PdfViewerDocumentProvider } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { useViewerDocumentIdentityController } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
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
    activeProjectId: projectId,
    requestedProjectId,
    setProjectScopedRouteState,
  } = useActiveProject();
  const { documentIds: selectedDocumentIds, setDocumentIds } =
    useWorkspaceRouteState();
  const projectDocumentsQuery = useProjectDocuments(apiUrl, projectId);
  const projectDocuments = useMemo(
    () => projectDocumentsQuery.data ?? [],
    [projectDocumentsQuery.data],
  );
  const projectDocumentsLoaded =
    !projectId ||
    projectDocumentsQuery.isSuccess ||
    projectDocumentsQuery.isError;
  const { ensureProjectByName } = useProjectActions({
    activeProjectId: projectId,
    apiUrl,
    projectId: requestedProjectId,
    setProjectScopedRouteState,
  });
  const setSelectedDocumentIds = useCallback(
    (nextDocumentIds: string[]) => {
      void setDocumentIds(nextDocumentIds);
    },
    [setDocumentIds],
  );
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
  const viewerIdentity = useViewerDocumentIdentityController({
    getViewerState: pdfAdapter.selectors.getViewerState,
    localUploadBackendDocumentIds:
      uploadController.localUploadBackendDocumentIds,
  });
  const highlightController = usePdfViewerHighlightController({
    citationHighlightPort: pdfAdapter.citationHighlightPort,
    openBackendDocument: pdfAdapter.actions.openBackendDocument,
    projectDocuments,
    transientAnnotationPort: pdfAdapter.transientAnnotationPort,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });

  usePdfViewerAnnotationController({
    annotationAutosavePort: pdfAdapter.annotationAutosavePort,
    apiUrl,
    clearDocumentHighlights: highlightController.clearDocumentHighlights,
    handleAnnotationEventRef,
    highlightRefs: highlightController.highlightRefs,
    restoreDocumentHighlights: highlightController.restoreDocumentHighlights,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });
  usePdfViewerSelectionController({
    apiUrl,
    clearDocumentHighlights: highlightController.clearDocumentHighlights,
    clearPendingSelectionForDocument,
    getViewerDocuments: pdfAdapter.selectors.getViewerDocuments,
    highlightOpenDocumentRegions:
      highlightController.highlightOpenDocumentRegions,
    setPendingSelection,
    syncPendingSelectionRef,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });
  usePdfViewerWorkspaceController({
    activateDocument: documentFacade.activateDocument,
    clearPendingSelection,
    currentPageByDocument: documentFacade.currentPageByDocument,
    hydrationScopeKey: `${apiUrl}:${projectId}`,
    isReady: documentFacade.isReady,
    openDocument: documentFacade.openDocument,
    pendingSelection,
    projectDocuments,
    projectDocumentsLoaded,
    projectId,
    selectedDocumentIds,
    setSelectedDocumentIds,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });

  const currentPdfFacade = usePdfCurrentContextController({
    getCurrentPageByDocument: pdfAdapter.selectors.getCurrentPageByDocument,
    getViewerState: pdfAdapter.selectors.getViewerState,
    viewerIdentity,
  });
  const geometryFacade = usePdfViewerGeometryController({
    activeViewerDocumentId: documentFacade.viewerState.activeDocumentId,
    geometry: pdfAdapter.geometry,
    viewerIdentity,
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
                {children}
              </PdfCurrentProvider>
            </PdfViewerGeometryProvider>
          </PdfViewerHighlightProvider>
        </PdfViewerUploadProvider>
      </PdfViewerDocumentProvider>
    </EmbedPdfViewerMountProvider>
  );
}
