"use client";

import { type ReactNode } from "react";

import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { PdfWorkspaceHydrationFailureContext } from "./pdf-workspace-hydration-failure-context";
import { PdfWorkspaceHydrationReadinessContext } from "./pdf-workspace-hydration-readiness-context";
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
  const documentFacade = usePdfViewerDocument();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const { hydratedScopeKey, hydrationFailure } = usePdfWorkspaceSync({
    activateDocument: documentFacade.activateDocument,
    apiUrl,
    closeDocument: documentFacade.closeDocument,
    currentPageByDocument: documentFacade.currentPageByDocument,
    getViewerSnapshot: documentFacade.getViewerSnapshot,
    hasDocumentIdsQuery,
    hydrationScopeKey: `${apiUrl}:${projectId}:${threadId ?? ""}`,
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
    <PdfWorkspaceHydrationReadinessContext.Provider value={hydratedScopeKey}>
      <PdfWorkspaceHydrationFailureContext.Provider value={hydrationFailure}>
        {children}
      </PdfWorkspaceHydrationFailureContext.Provider>
    </PdfWorkspaceHydrationReadinessContext.Provider>
  );
}
