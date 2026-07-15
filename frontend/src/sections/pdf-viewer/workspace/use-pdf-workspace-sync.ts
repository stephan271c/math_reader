import { useCallback, useMemo } from "react";
import { toast } from "sonner";

import type { DocumentRead } from "@/lib/api/backend";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import { ApiError, isApiErrorStatus } from "@/lib/api/errors";
import type {
  ChatThreadWorkspaceStateForApi,
  ChatThreadWorkspaceStateUpdateForApi,
} from "@/lib/api/chat";
import { logApiError } from "@/lib/frontend-logger";
import type { VisibleWorkspaceScope } from "@/lib/workspace/visible-scope";
import {
  createThreadWorkspacePayloadFromViewerState,
  sameThreadWorkspaceState,
  threadWorkspaceReadToProjectWorkspace,
  threadWorkspaceUpdateFromRead,
} from "@/lib/workspace/thread-state";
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
import { useSelectedDocumentIdsSync } from "./use-selected-document-ids-sync";
import { useWorkspacePersistence } from "./use-workspace-persistence";

interface UsePdfWorkspaceSyncOptions {
  activateDocument: (documentId: string) => void;
  apiUrl: string;
  closeDocument: (documentId: string) => Promise<void>;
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

function rejectedBackendDocumentIdsForError(
  error: unknown,
): Set<string> | null {
  if (
    !(error instanceof ApiError) ||
    error.code !== "chat_workspace_state_invalid"
  ) {
    return null;
  }
  const documentIds = error.details?.document_ids;
  if (!Array.isArray(documentIds)) {
    return null;
  }
  const explicitDocumentIds = documentIds.filter(
    (documentId): documentId is string =>
      typeof documentId === "string" && documentId.length > 0,
  );
  return explicitDocumentIds.length > 0 ? new Set(explicitDocumentIds) : null;
}

export function usePdfWorkspaceSync({
  activateDocument,
  apiUrl,
  closeDocument,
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
  const threadWorkspacePayload = useMemo(
    () =>
      threadWorkspace ? threadWorkspaceUpdateFromRead(threadWorkspace) : null,
    [threadWorkspace],
  );
  const viewerThreadWorkspacePayload = useMemo(
    () =>
      threadId && projectDocumentsReadyForWorkspaceSync
        ? createThreadWorkspacePayloadFromViewerState({
            currentPageByDocument,
            projectDocuments,
            viewerIdentity,
            viewerState,
          })
        : null,
    [
      currentPageByDocument,
      projectDocuments,
      projectDocumentsReadyForWorkspaceSync,
      threadId,
      viewerIdentity,
      viewerState,
    ],
  );
  const canSkipThreadHydration = Boolean(
    threadId &&
    threadWorkspaceLoaded &&
    threadWorkspacePayload &&
    viewerThreadWorkspacePayload &&
    sameThreadWorkspaceState(
      threadWorkspacePayload,
      viewerThreadWorkspacePayload,
    ),
  );
  const persistedWorkspace = useWorkspaceStateStore((state) =>
    projectId ? state.projects[projectId] : undefined,
  );
  const workspaceForHydration = threadId
    ? threadWorkspace
      ? threadWorkspaceReadToProjectWorkspace(threadWorkspace)
      : undefined
    : persistedWorkspace;
  const useRouteDocumentIds = !threadId && hasDocumentIdsQuery;
  const hydrationDesiredState = useMemo(
    () =>
      derivePdfWorkspaceHydrationDesiredState({
        apiUrl,
        hasDocumentIdsQuery: useRouteDocumentIds,
        hydrationScopeKey,
        persistedWorkspace: workspaceForHydration,
        projectDocuments,
        projectDocumentsLoaded:
          projectDocumentsReadyForWorkspaceSync && threadWorkspaceLoaded,
        projectId,
        reconcileOpenDocuments: Boolean(threadId) && !canSkipThreadHydration,
        selectedDocumentIds,
        threadId,
      }),
    [
      apiUrl,
      hydrationScopeKey,
      projectDocuments,
      projectDocumentsReadyForWorkspaceSync,
      projectId,
      canSkipThreadHydration,
      selectedDocumentIds,
      threadId,
      threadWorkspaceLoaded,
      useRouteDocumentIds,
      workspaceForHydration,
    ],
  );
  const seededThreadWorkspacePayload = useMemo(
    () =>
      canSkipThreadHydration && threadWorkspacePayload && threadId
        ? {
            payload: threadWorkspacePayload,
            scopeKey: hydrationScopeKey,
          }
        : null,
    [
      canSkipThreadHydration,
      hydrationScopeKey,
      threadId,
      threadWorkspacePayload,
    ],
  );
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
  const handleThreadWorkspacePatchError = useCallback(
    async ({
      error,
      isCurrent,
    }: {
      error: unknown;
      isCurrent: () => boolean;
      payload: ChatThreadWorkspaceStateUpdateForApi;
      scopeKey: string;
    }) => {
      if (isApiErrorStatus(error, 404)) {
        logApiError("Failed to update thread workspace", error);
        return { disableThreadPatchForScope: true, recoverable: true };
      }

      const rejectedDocumentIds = rejectedBackendDocumentIdsForError(error);
      if (!rejectedDocumentIds) {
        return { recoverable: false };
      }
      logApiError("Failed to update thread workspace", error);

      let removedDocumentCount = 0;
      for (const viewerDocumentId of viewerState.openDocumentIds) {
        if (!isCurrent()) {
          return { recoverable: true };
        }
        const backendDocumentId =
          viewerIdentity.backendDocumentIdForViewerId(viewerDocumentId);
        if (!backendDocumentId || !rejectedDocumentIds.has(backendDocumentId)) {
          continue;
        }
        try {
          await closeDocument(viewerDocumentId);
          removedDocumentCount += 1;
        } catch (closeError) {
          if (!isCurrent()) {
            return { recoverable: true };
          }
          logApiError(
            "Failed to reconcile rejected thread workspace",
            closeError,
          );
        }
      }
      if (!isCurrent()) {
        return { recoverable: true };
      }
      if (removedDocumentCount > 0) {
        toast.message("Some PDFs were removed from this thread workspace.", {
          description:
            "The server rejected stale or unavailable document references.",
        });
      }
      return { recoverable: true };
    },
    [closeDocument, viewerIdentity, viewerState.openDocumentIds],
  );

  const reportHydrationFailure = useCallback(
    (failure: PdfWorkspaceHydrationFailure) => {
      logApiError("Failed to hydrate PDF workspace", failure.error);
    },
    [],
  );
  const hydration = useProjectDocumentHydration({
    activateDocument,
    closeDocument,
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

  useWorkspacePersistence({
    apiUrl,
    currentPageByDocument,
    hydrationScopeKey,
    isWorkspaceHydrated:
      isWorkspaceHydrated && projectDocumentsReadyForWorkspaceSync,
    onThreadWorkspacePatchError: handleThreadWorkspacePatchError,
    projectDocuments,
    projectId,
    seededThreadWorkspacePayload,
    threadId,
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
