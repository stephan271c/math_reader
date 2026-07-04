"use client";

import { useCallback, useEffect, useMemo } from "react";

import { useActiveProject } from "@/hooks/use-active-project";
import { useChatThread, useProjectDocuments } from "@/hooks/use-server-state";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import { usePdfViewerDocumentFacadeRuntime } from "@/sections/pdf-viewer/pdf-viewer-document-runtime";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { usePdfViewerWorkspaceController } from "./use-pdf-viewer-workspace-controller";

export function PdfViewerWorkspaceRuntime() {
  const {
    apiUrl,
    activeProjectId: projectId,
    setProjectScopedRouteState,
  } = useActiveProject();
  const {
    documentIds: selectedDocumentIds,
    setDocumentIds,
    threadId,
  } = useWorkspaceRouteState();
  const documentFacade = usePdfViewerDocumentFacadeRuntime();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const selectedThreadQuery = useChatThread(apiUrl, threadId ?? "", {
    enabled: Boolean(threadId),
  });
  const selectedThread = selectedThreadQuery.data ?? null;
  const effectiveProjectId = selectedThread?.project_id ?? projectId;
  const projectDocumentsQuery = useProjectDocuments(apiUrl, effectiveProjectId);
  const projectDocuments = useMemo(
    () => projectDocumentsQuery.data ?? [],
    [projectDocumentsQuery.data],
  );
  const projectDocumentsLoaded =
    !effectiveProjectId ||
    projectDocumentsQuery.isSuccess ||
    projectDocumentsQuery.isError;
  const threadWorkspaceLoaded =
    !threadId || selectedThreadQuery.isSuccess || selectedThreadQuery.isError;
  const setSelectedDocumentIds = useCallback(
    (nextDocumentIds: string[]) => {
      void setDocumentIds(nextDocumentIds);
    },
    [setDocumentIds],
  );

  useEffect(() => {
    if (
      !threadId ||
      !selectedThread ||
      selectedThread.project_id === projectId
    ) {
      return;
    }
    void setProjectScopedRouteState({
      documentIds: null,
      projectId: selectedThread.project_id,
      threadId: selectedThread.id,
    });
  }, [projectId, selectedThread, setProjectScopedRouteState, threadId]);

  usePdfViewerWorkspaceController({
    activateDocument: documentFacade.activateDocument,
    apiUrl,
    closeDocument: documentFacade.closeDocument,
    currentPageByDocument: documentFacade.currentPageByDocument,
    hydrationScopeKey: `${apiUrl}:${effectiveProjectId}:${threadId ?? ""}`,
    isReady: documentFacade.isReady,
    openDocument: documentFacade.openDocument,
    projectDocuments,
    projectDocumentsLoaded,
    projectId: effectiveProjectId,
    selectedDocumentIds,
    setSelectedDocumentIds,
    threadId: threadId ?? null,
    threadWorkspace: selectedThread?.workspaceState ?? null,
    threadWorkspaceLoaded,
    viewerIdentity,
    viewerState: documentFacade.viewerState,
  });

  return null;
}
