import { useEffect, useMemo, useRef, useState } from "react";

import type { DocumentRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import type { ChatThreadWorkspaceStateForApi } from "@/lib/chat-api";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import type { OpenDocumentOptions } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import { useProjectDocumentHydration } from "./use-project-document-hydration";
import { useSelectedDocumentIdsSync } from "./use-selected-document-ids-sync";
import { useThreadWorkspaceHandoff } from "./thread-workspace-handoff";
import { useWorkspacePersistence } from "./use-workspace-persistence";

interface UsePdfWorkspaceSyncOptions {
  activateDocument: (documentId: string) => void;
  apiUrl: string;
  closeDocument: (documentId: string) => Promise<void>;
  currentPageByDocument: Record<string, number>;
  hasDocumentIdsQuery: boolean;
  hydrationScopeKey: string;
  isReady: boolean;
  openDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  projectDocuments: DocumentRead[];
  projectDocumentsReadyForWorkspaceSync: boolean;
  projectId: string;
  selectedDocumentIds: string[];
  setSelectedDocumentIds: (documentIds: string[]) => void;
  threadId: string | null;
  threadWorkspace: ChatThreadWorkspaceStateForApi | null;
  threadWorkspaceLoaded: boolean;
  viewerIdentity: ViewerDocumentIdentityResolver;
  viewerState: ViewerState;
}

export function usePdfWorkspaceSync({
  activateDocument,
  apiUrl,
  closeDocument,
  currentPageByDocument,
  hasDocumentIdsQuery,
  hydrationScopeKey,
  isReady,
  openDocument,
  projectDocuments,
  projectDocumentsReadyForWorkspaceSync,
  projectId,
  selectedDocumentIds,
  setSelectedDocumentIds,
  threadId,
  threadWorkspace,
  threadWorkspaceLoaded,
  viewerIdentity,
  viewerState,
}: UsePdfWorkspaceSyncOptions) {
  const [hydratedScopeKey, setHydratedScopeKey] = useState<string | null>(null);
  const consumedHandoffScopeKeyRef = useRef<string | null>(null);
  const { clearThreadWorkspaceHandoff, threadWorkspaceHandoff } =
    useThreadWorkspaceHandoff();
  const matchingThreadWorkspaceHandoff =
    threadWorkspaceHandoff &&
    threadWorkspaceHandoff.apiUrl === apiUrl &&
    threadWorkspaceHandoff.projectId === projectId &&
    threadWorkspaceHandoff.threadId === threadId &&
    consumedHandoffScopeKeyRef.current !== hydrationScopeKey
      ? threadWorkspaceHandoff
      : null;
  const effectiveHydratedScopeKey = matchingThreadWorkspaceHandoff
    ? hydrationScopeKey
    : hydratedScopeKey;
  const isWorkspaceHydrated = effectiveHydratedScopeKey === hydrationScopeKey;
  const persistedWorkspace = useWorkspaceStateStore((state) =>
    projectId ? state.projects[projectId] : undefined,
  );
  const workspaceForHydration = threadId
    ? threadWorkspace
      ? { ...threadWorkspace, updatedAt: "" }
      : undefined
    : persistedWorkspace;
  const useRouteDocumentIds = !threadId && hasDocumentIdsQuery;
  const seededThreadWorkspacePayload = useMemo(
    () =>
      matchingThreadWorkspaceHandoff?.seedPersistenceSignature
        ? {
            payload: matchingThreadWorkspaceHandoff.workspaceState,
            scopeKey: hydrationScopeKey,
          }
        : null,
    [hydrationScopeKey, matchingThreadWorkspaceHandoff],
  );

  useProjectDocumentHydration({
    activateDocument,
    closeDocument,
    hasDocumentIdsQuery: useRouteDocumentIds,
    hydratedScopeKey: effectiveHydratedScopeKey,
    hydrationScopeKey,
    isReady,
    markHydrated: setHydratedScopeKey,
    openDocument,
    persistedWorkspace: workspaceForHydration,
    projectDocuments,
    projectDocumentsLoaded:
      projectDocumentsReadyForWorkspaceSync && threadWorkspaceLoaded,
    projectId,
    reconcileOpenDocuments: Boolean(threadId),
    selectedDocumentIds,
    viewerIdentity,
    viewerState,
  });

  useWorkspacePersistence({
    apiUrl,
    closeDocument,
    currentPageByDocument,
    hydrationScopeKey,
    isWorkspaceHydrated:
      isWorkspaceHydrated && projectDocumentsReadyForWorkspaceSync,
    projectDocuments,
    projectId,
    seededThreadWorkspacePayload,
    threadId,
    viewerIdentity,
    viewerState,
  });

  useEffect(() => {
    if (!matchingThreadWorkspaceHandoff) {
      return;
    }

    consumedHandoffScopeKeyRef.current = hydrationScopeKey;
    setHydratedScopeKey(hydrationScopeKey);
    clearThreadWorkspaceHandoff(matchingThreadWorkspaceHandoff);
  }, [
    clearThreadWorkspaceHandoff,
    hydrationScopeKey,
    matchingThreadWorkspaceHandoff,
  ]);

  useSelectedDocumentIdsSync({
    isWorkspaceHydrated: isWorkspaceHydrated && !threadId,
    selectedDocumentIds,
    setSelectedDocumentIds,
    viewerIdentity,
    viewerState,
  });
}
