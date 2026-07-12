import { useCallback, useEffect, useMemo, useRef } from "react";
import { toast } from "sonner";

import type { DocumentRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { ApiError, isApiErrorCode, isApiErrorStatus } from "@/lib/api-errors";
import type {
  ChatThreadWorkspaceStateForApi,
  ChatThreadWorkspaceStateUpdateForApi,
} from "@/lib/chat-api";
import { logApiError } from "@/lib/frontend-logger";
import {
  createThreadWorkspacePayloadFromViewerState,
  sameThreadWorkspaceState,
  threadWorkspaceReadToProjectWorkspace,
  threadWorkspaceUpdateFromRead,
} from "@/lib/thread-workspace-state";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import type { OpenDocumentOptions } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import type { VisibleWorkspaceScope } from "@/sections/workspace/workspace-navigation";
import type {
  PdfWorkspaceHydrationFailure,
  PdfWorkspaceHydrationViewerSnapshot,
} from "./pdf-workspace-hydration-coordinator";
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
  isReady: boolean;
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

function isRecoverableWorkspacePatchError(error: unknown): boolean {
  return (
    isApiErrorCode(error, "chat_workspace_state_invalid") ||
    isApiErrorStatus(error, 404) ||
    isApiErrorStatus(error, 422)
  );
}

function stringArrayFromErrorDetail(value: unknown): string[] | null {
  if (!Array.isArray(value)) {
    return null;
  }
  const documentIds = value.filter(
    (documentId): documentId is string =>
      typeof documentId === "string" && documentId.length > 0,
  );
  return documentIds.length > 0 ? documentIds : null;
}

function rejectedBackendDocumentIdsForError(
  error: unknown,
  payload: ChatThreadWorkspaceStateUpdateForApi,
): Set<string> {
  if (error instanceof ApiError) {
    const details = error.details ?? {};
    const explicitDocumentIds =
      stringArrayFromErrorDetail(details.invalidDocumentIds) ??
      stringArrayFromErrorDetail(details.invalid_document_ids) ??
      stringArrayFromErrorDetail(details.documentIds) ??
      stringArrayFromErrorDetail(details.document_ids);
    if (explicitDocumentIds) {
      return new Set(explicitDocumentIds);
    }
  }

  if (
    isApiErrorCode(error, "chat_workspace_state_invalid") ||
    isApiErrorStatus(error, 422)
  ) {
    return new Set(payload.openDocumentIds);
  }

  return new Set();
}

export function usePdfWorkspaceSync({
  activateDocument,
  apiUrl,
  closeDocument,
  currentPageByDocument,
  getViewerSnapshot,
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
        isReady,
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
      isReady,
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
      payload,
    }: {
      error: unknown;
      isCurrent: () => boolean;
      payload: ChatThreadWorkspaceStateUpdateForApi;
      scopeKey: string;
    }) => {
      if (!isRecoverableWorkspacePatchError(error)) {
        return { recoverable: false };
      }
      logApiError("Failed to update thread workspace", error);

      const rejectedDocumentIds = rejectedBackendDocumentIdsForError(
        error,
        payload,
      );
      try {
        await Promise.all(
          viewerState.openDocumentIds.map(async (viewerDocumentId) => {
            const backendDocumentId =
              viewerIdentity.backendDocumentIdForViewerId(viewerDocumentId);
            if (
              !backendDocumentId ||
              rejectedDocumentIds.has(backendDocumentId)
            ) {
              await closeDocument(viewerDocumentId);
            }
          }),
        );
      } catch (closeError) {
        if (isCurrent()) {
          logApiError(
            "Failed to reconcile rejected thread workspace",
            closeError,
          );
        }
      }
      if (!isCurrent()) {
        return {
          disableThreadPatchForScope: isApiErrorStatus(error, 404),
          recoverable: true,
        };
      }
      toast.message("Some PDFs were removed from this thread workspace.", {
        description:
          "The server rejected stale or unavailable document references.",
      });
      return {
        disableThreadPatchForScope: isApiErrorStatus(error, 404),
        recoverable: true,
      };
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
  const presentedHydrationFailureRef = useRef<{
    error: unknown;
    targetKey: string;
  } | null>(null);
  useEffect(() => {
    if (hydrationStatus.status !== "failed") {
      presentedHydrationFailureRef.current = null;
      return;
    }

    const failedStatus = hydrationStatus;
    const presentedFailure = presentedHydrationFailureRef.current;
    if (
      presentedFailure?.targetKey === failedStatus.targetKey &&
      presentedFailure.error === failedStatus.error
    ) {
      return;
    }
    presentedHydrationFailureRef.current = {
      error: failedStatus.error,
      targetKey: failedStatus.targetKey,
    };

    toast.error("Failed to load PDF workspace", {
      action: {
        label: "Retry",
        onClick: () => {
          if (retryFailedTarget(failedStatus.targetKey)) {
            presentedHydrationFailureRef.current = null;
          }
        },
      },
      description:
        failedStatus.error instanceof Error
          ? failedStatus.error.message
          : "The PDF viewer could not restore this workspace.",
      id: `pdf-workspace-hydration:${failedStatus.targetKey}`,
    });
  }, [hydrationStatus, retryFailedTarget]);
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
}
