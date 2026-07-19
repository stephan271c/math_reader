"use client";

import { useMemo, type ReactNode } from "react";

import type { VisibleWorkspaceScope } from "@/lib/workspace/visible-scope";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { PdfWorkspaceHydrationFailureContext } from "./pdf-workspace-hydration-failure-context";
import { usePdfWorkspaceCaptureRegistration } from "./use-pdf-workspace-capture-registration";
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
  const visibleScope = useMemo<VisibleWorkspaceScope>(
    () => ({ apiUrl, projectId, threadId: threadId ?? null }),
    [apiUrl, projectId, threadId],
  );
  const { hydratedScope, hydrationFailure } = usePdfWorkspaceSync({
    activateDocument: documentFacade.activateDocument,
    currentPageByDocument: documentFacade.currentPageByDocument,
    getViewerSnapshot: documentFacade.getViewerSnapshot,
    hasDocumentIdsQuery,
    openDocument: documentFacade.openDocumentForHydration,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    scope: visibleScope,
    selectedDocumentIds,
    setSelectedDocumentIds: setRouteDocumentIds,
    threadWorkspace: selectedThreadWorkspace.workspaceState,
    threadWorkspaceLoaded: selectedThreadWorkspace.loaded,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });
  usePdfWorkspaceCaptureRegistration({
    getViewerSnapshot: documentFacade.getViewerSnapshot,
    hydratedScope,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    scope: visibleScope,
    viewerIdentity,
  });

  return (
    <PdfWorkspaceHydrationFailureContext.Provider value={hydrationFailure}>
      {children}
    </PdfWorkspaceHydrationFailureContext.Provider>
  );
}
