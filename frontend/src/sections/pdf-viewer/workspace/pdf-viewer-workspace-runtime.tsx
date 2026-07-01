"use client";

import { useCallback, useMemo } from "react";

import { useActiveProject } from "@/hooks/use-active-project";
import { useProjectDocuments } from "@/hooks/use-server-state";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import { usePdfViewerDocumentFacadeRuntime } from "@/sections/pdf-viewer/pdf-viewer-document-runtime";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { usePdfViewerWorkspaceController } from "./use-pdf-viewer-workspace-controller";

export function PdfViewerWorkspaceRuntime() {
  const { apiUrl, activeProjectId: projectId } = useActiveProject();
  const { documentIds: selectedDocumentIds, setDocumentIds } =
    useWorkspaceRouteState();
  const documentFacade = usePdfViewerDocumentFacadeRuntime();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const projectDocumentsQuery = useProjectDocuments(apiUrl, projectId);
  const projectDocuments = useMemo(
    () => projectDocumentsQuery.data ?? [],
    [projectDocumentsQuery.data],
  );
  const projectDocumentsLoaded =
    !projectId ||
    projectDocumentsQuery.isSuccess ||
    projectDocumentsQuery.isError;
  const setSelectedDocumentIds = useCallback(
    (nextDocumentIds: string[]) => {
      void setDocumentIds(nextDocumentIds);
    },
    [setDocumentIds],
  );

  usePdfViewerWorkspaceController({
    activateDocument: documentFacade.activateDocument,
    currentPageByDocument: documentFacade.currentPageByDocument,
    hydrationScopeKey: `${apiUrl}:${projectId}`,
    isReady: documentFacade.isReady,
    openDocument: documentFacade.openDocument,
    projectDocuments,
    projectDocumentsLoaded,
    projectId,
    selectedDocumentIds,
    setSelectedDocumentIds,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });

  return null;
}
