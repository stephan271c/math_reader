"use client";

import { type ReactNode } from "react";

import { usePdfViewerDocumentFacadeRuntime } from "@/sections/pdf-viewer/pdf-viewer-document-runtime";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { PdfWorkspaceHydrationFailureContext } from "./pdf-workspace-hydration-failure-context";
import { usePdfWorkspaceSync } from "./use-pdf-workspace-sync";

export function PdfViewerWorkspaceRuntime({
  children,
}: {
  children: ReactNode;
}) {
  const {
    apiUrl,
    activeProjectId: projectId,
    documentIds: selectedDocumentIds,
    hasDocumentIdsQuery,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    selectedThreadWorkspace,
    threadId,
  } = useWorkspaceScope();
  const { setSelectedDocumentIds: setRouteDocumentIds } =
    useWorkspaceNavigation();
  const documentFacade = usePdfViewerDocumentFacadeRuntime();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const hydrationFailure = usePdfWorkspaceSync({
    activateDocument: documentFacade.activateDocument,
    apiUrl,
    closeDocument: documentFacade.closeDocument,
    currentPageByDocument: documentFacade.currentPageByDocument,
    getViewerSnapshot: documentFacade.getViewerSnapshot,
    hasDocumentIdsQuery,
    hydrationScopeKey: `${apiUrl}:${projectId}:${threadId ?? ""}`,
    isReady: documentFacade.isReady,
    openDocument: documentFacade.openDocumentForHydration,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    projectId,
    selectedDocumentIds,
    setSelectedDocumentIds: setRouteDocumentIds,
    threadId: threadId ?? null,
    threadWorkspace: selectedThreadWorkspace.workspaceState,
    threadWorkspaceLoaded: selectedThreadWorkspace.loaded,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });

  return (
    <PdfWorkspaceHydrationFailureContext.Provider value={hydrationFailure}>
      {children}
    </PdfWorkspaceHydrationFailureContext.Provider>
  );
}
