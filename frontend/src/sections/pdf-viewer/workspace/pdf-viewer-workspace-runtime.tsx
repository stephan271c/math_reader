"use client";

import { useMemo, type ReactNode } from "react";

import {
  sameVisibleWorkspaceScope,
  type VisibleWorkspaceScope,
} from "@/lib/workspace/visible-scope";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfAdapterDocument } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-context";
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
    projectDocumentsFailure,
    projectDocumentListReady,
    selectedThreadWorkspace,
    threadId,
  } = useWorkspaceScope();
  const { setSelectedDocumentIds: setRouteDocumentIds } =
    useWorkspaceNavigation();
  const documentFacade = usePdfViewerDocument();
  const { actions } = usePdfAdapterDocument();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const visibleScope = useMemo<VisibleWorkspaceScope>(
    () => ({ projectId, threadId: threadId ?? null }),
    [projectId, threadId],
  );
  const { restoredWorkspaceScope, hydrationFailure } = usePdfWorkspaceSync({
    // Hydration restores the underlying PDF without changing the selected pane.
    activateDocument: actions.activateDocument,
    apiUrl,
    currentPageByDocument: documentFacade.currentPageByDocument,
    getViewerSnapshot: documentFacade.getViewerSnapshot,
    hasDocumentIdsQuery,
    openDocument: documentFacade.openDocumentForHydration,
    projectDocuments,
    projectDocumentListReady,
    scope: visibleScope,
    selectedDocumentIds,
    setSelectedDocumentIds: setRouteDocumentIds,
    threadWorkspace: selectedThreadWorkspace.workspaceState,
    threadWorkspaceLoaded: selectedThreadWorkspace.loaded,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });
  const workspaceReadiness =
    projectDocumentsFailure || hydrationFailure
      ? "failed"
      : restoredWorkspaceScope &&
          sameVisibleWorkspaceScope(restoredWorkspaceScope, visibleScope) &&
          projectDocumentListReady
        ? "ready"
        : "pending";
  usePdfWorkspaceCaptureRegistration({
    getViewerSnapshot: documentFacade.getViewerSnapshot,
    restoredWorkspaceScope,
    projectDocuments,
    projectDocumentListReady,
    readiness: workspaceReadiness,
    scope: visibleScope,
    viewerIdentity,
  });

  const readerFailure = projectDocumentsFailure
    ? {
        error: projectDocumentsFailure.error,
        retry: projectDocumentsFailure.retry,
        targetKey: JSON.stringify([
          projectDocumentsFailure.projectId,
          "project-documents",
        ]),
        title: "Failed to load project documents",
      }
    : hydrationFailure;

  return (
    <PdfWorkspaceHydrationFailureContext.Provider value={readerFailure}>
      {children}
    </PdfWorkspaceHydrationFailureContext.Provider>
  );
}
