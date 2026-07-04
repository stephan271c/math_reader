"use client";

import { useCallback } from "react";

import { usePdfViewerDocumentFacadeRuntime } from "@/sections/pdf-viewer/pdf-viewer-document-runtime";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { usePdfViewerWorkspaceController } from "./use-pdf-viewer-workspace-controller";

export function PdfViewerWorkspaceRuntime() {
  const {
    apiUrl,
    activeProjectId: projectId,
    documentIds: selectedDocumentIds,
    documentRouteInput,
    hasDocumentIdsQuery,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    selectedThreadWorkspace,
    threadId,
  } = useWorkspaceScope();
  const { setDocumentIds } = documentRouteInput;
  const documentFacade = usePdfViewerDocumentFacadeRuntime();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const setSelectedDocumentIds = useCallback(
    (nextDocumentIds: string[]) => {
      void setDocumentIds(nextDocumentIds);
    },
    [setDocumentIds],
  );
  usePdfViewerWorkspaceController({
    activateDocument: documentFacade.activateDocument,
    apiUrl,
    closeDocument: documentFacade.closeDocument,
    currentPageByDocument: documentFacade.currentPageByDocument,
    hasDocumentIdsQuery,
    hydrationScopeKey: `${apiUrl}:${projectId}:${threadId ?? ""}`,
    isReady: documentFacade.isReady,
    openDocument: documentFacade.openDocument,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    projectId,
    selectedDocumentIds,
    setSelectedDocumentIds,
    threadId: threadId ?? null,
    threadWorkspace: selectedThreadWorkspace.workspaceState,
    threadWorkspaceLoaded: selectedThreadWorkspace.loaded,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });

  return null;
}
