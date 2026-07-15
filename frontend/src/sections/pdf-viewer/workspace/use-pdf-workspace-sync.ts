import { useCallback, useMemo } from "react";

import type { DocumentRead } from "@/lib/api/backend";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import type { ChatThreadWorkspaceStateForApi } from "@/lib/api/chat";
import { logApiError } from "@/lib/frontend-logger";
import type { VisibleWorkspaceScope } from "@/lib/workspace/visible-scope";
import { threadWorkspaceReadToProjectWorkspace } from "@/lib/workspace/thread-state";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import type { OpenDocumentOptions } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import type {
  PdfWorkspaceHydrationFailure,
  PdfWorkspaceHydrationViewerSnapshot,
} from "./pdf-workspace-hydration-coordinator";
import type { PdfWorkspaceHydrationFailureView } from "./pdf-workspace-hydration-failure-context";
import {
  derivePdfWorkspaceHydrationDesiredState,
  useProjectDocumentHydration,
} from "./use-project-document-hydration";
import { useProjectWorkspacePersistence } from "./use-project-workspace-persistence";
import { useSelectedDocumentIdsSync } from "./use-selected-document-ids-sync";

interface UsePdfWorkspaceSyncOptions {
  activateDocument: (documentId: string) => void;
  apiUrl: string;
  currentPageByDocument: Readonly<Record<string, number>>;
  getViewerSnapshot: () => PdfWorkspaceHydrationViewerSnapshot;
  hasDocumentIdsQuery: boolean;
  hydrationScopeKey: string;
  openDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  projectDocuments: DocumentRead[];
  projectDocumentsReadyForWorkspaceSync: boolean;
  projectId: string;
  selectedDocumentIds: string[];
  setSelectedDocumentIds: (input: {
    documentIds: string[];
    visibleScope: VisibleWorkspaceScope;
  }) => void | Promise<void>;
  threadId: string | null;
  threadWorkspace: ChatThreadWorkspaceStateForApi | null;
  threadWorkspaceLoaded: boolean;
  viewerIdentity: ViewerDocumentIdentityResolver;
  viewerState: ViewerState;
}

export type PdfWorkspaceSyncState = Readonly<{
  hydratedScopeKey: string | null;
  hydrationFailure: PdfWorkspaceHydrationFailureView | null;
}>;

export function usePdfWorkspaceHydrationDesiredState({
  apiUrl,
  hasDocumentIdsQuery,
  hydrationScopeKey,
  projectDocuments,
  projectDocumentsReadyForWorkspaceSync,
  projectId,
  selectedDocumentIds,
  threadId,
  threadWorkspace,
  threadWorkspaceLoaded,
}: Pick<
  UsePdfWorkspaceSyncOptions,
  | "apiUrl"
  | "hasDocumentIdsQuery"
  | "hydrationScopeKey"
  | "projectDocuments"
  | "projectDocumentsReadyForWorkspaceSync"
  | "projectId"
  | "selectedDocumentIds"
  | "threadId"
  | "threadWorkspace"
  | "threadWorkspaceLoaded"
>) {
  const persistedWorkspace = useWorkspaceStateStore((state) =>
    projectId ? state.projects[projectId] : undefined,
  );
  const threadWorkspaceForHydration = useMemo(
    () =>
      threadWorkspace
        ? threadWorkspaceReadToProjectWorkspace(threadWorkspace)
        : undefined,
    [threadWorkspace],
  );
  const threadHydrationDesiredState = useMemo(() => {
    if (!threadId) return null;

    return derivePdfWorkspaceHydrationDesiredState({
      apiUrl,
      hasDocumentIdsQuery: false,
      hydrationScopeKey,
      persistedWorkspace: threadWorkspaceForHydration,
      projectDocuments,
      projectDocumentsLoaded:
        projectDocumentsReadyForWorkspaceSync && threadWorkspaceLoaded,
      projectId,
      selectedDocumentIds: [],
      threadId,
    });
  }, [
    apiUrl,
    hydrationScopeKey,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    projectId,
    threadId,
    threadWorkspaceForHydration,
    threadWorkspaceLoaded,
  ]);
  const projectHydrationDesiredState = useMemo(
    () =>
      derivePdfWorkspaceHydrationDesiredState({
        apiUrl,
        hasDocumentIdsQuery,
        hydrationScopeKey,
        persistedWorkspace,
        projectDocuments,
        projectDocumentsLoaded: projectDocumentsReadyForWorkspaceSync,
        projectId,
        selectedDocumentIds,
        threadId: null,
      }),
    [
      apiUrl,
      hasDocumentIdsQuery,
      hydrationScopeKey,
      persistedWorkspace,
      projectDocuments,
      projectDocumentsReadyForWorkspaceSync,
      projectId,
      selectedDocumentIds,
    ],
  );

  return threadHydrationDesiredState ?? projectHydrationDesiredState;
}

export function usePdfWorkspaceSync({
  activateDocument,
  apiUrl,
  currentPageByDocument,
  getViewerSnapshot,
  hasDocumentIdsQuery,
  hydrationScopeKey,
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
}: UsePdfWorkspaceSyncOptions): PdfWorkspaceSyncState {
  const hydrationDesiredState = usePdfWorkspaceHydrationDesiredState({
    apiUrl,
    hasDocumentIdsQuery,
    hydrationScopeKey,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    projectId,
    selectedDocumentIds,
    threadId,
    threadWorkspace,
    threadWorkspaceLoaded,
  });
  const setSelectedDocumentIdsForVisibleScope = useCallback(
    (documentIds: string[]) =>
      setSelectedDocumentIds({
        documentIds,
        visibleScope: {
          apiUrl,
          projectId,
          threadId,
        },
      }),
    [apiUrl, projectId, setSelectedDocumentIds, threadId],
  );
  const reportHydrationFailure = useCallback(
    (failure: PdfWorkspaceHydrationFailure) => {
      logApiError("Failed to hydrate PDF workspace", failure.error);
    },
    [],
  );
  const hydration = useProjectDocumentHydration({
    activateDocument,
    desiredState: hydrationDesiredState,
    getViewerSnapshot,
    openDocument,
    reportFailure: reportHydrationFailure,
    viewerIdentity,
  });
  const { retryFailedTarget, status: hydrationStatus } = hydration;
  const isWorkspaceHydrated = Boolean(
    hydrationDesiredState.kind === "target" &&
    hydrationStatus.status === "hydrated" &&
    hydrationStatus.targetKey === hydrationDesiredState.targetKey,
  );

  useProjectWorkspacePersistence({
    currentPageByDocument,
    isWorkspaceHydrated:
      isWorkspaceHydrated && projectDocumentsReadyForWorkspaceSync,
    projectDocuments,
    projectId,
    viewerIdentity,
    viewerState,
  });

  useSelectedDocumentIdsSync({
    isWorkspaceHydrated: isWorkspaceHydrated && !threadId,
    selectedDocumentIds,
    setSelectedDocumentIds: setSelectedDocumentIdsForVisibleScope,
    viewerIdentity,
    viewerState,
  });

  return useMemo(() => {
    const hydrationFailure =
      hydrationStatus.status === "failed"
        ? {
            error: hydrationStatus.error,
            retry: () => retryFailedTarget(hydrationStatus.targetKey),
            targetKey: hydrationStatus.targetKey,
          }
        : null;
    return {
      hydratedScopeKey:
        isWorkspaceHydrated && projectDocumentsReadyForWorkspaceSync
          ? hydrationScopeKey
          : null,
      hydrationFailure,
    };
  }, [
    hydrationScopeKey,
    hydrationStatus,
    isWorkspaceHydrated,
    projectDocumentsReadyForWorkspaceSync,
    retryFailedTarget,
  ]);
}
