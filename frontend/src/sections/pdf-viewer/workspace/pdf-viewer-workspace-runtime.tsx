"use client";

import { useMemo, type ReactNode } from "react";

import {
  sameVisibleWorkspaceScope,
  type VisibleWorkspaceScope,
} from "@/lib/workspace/visible-scope";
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
    projectDocumentsFailure,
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
  const workspaceReadiness =
    projectDocumentsFailure || hydrationFailure
      ? "failed"
      : hydratedScope &&
          sameVisibleWorkspaceScope(hydratedScope, visibleScope) &&
          projectDocumentsReadyForWorkspaceSync
        ? "ready"
        : "pending";
  usePdfWorkspaceCaptureRegistration({
    getViewerSnapshot: documentFacade.getViewerSnapshot,
    hydratedScope,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    readiness: workspaceReadiness,
    scope: visibleScope,
    viewerIdentity,
  });

  const readerFailure = projectDocumentsFailure
    ? {
        error: projectDocumentsFailure.error,
        retry: projectDocumentsFailure.retry,
        targetKey: JSON.stringify([
          projectDocumentsFailure.apiUrl,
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
