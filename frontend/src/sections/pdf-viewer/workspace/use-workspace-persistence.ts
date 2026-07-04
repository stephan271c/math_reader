import { useEffect, useRef } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import type { DocumentRead } from "@/lib/backend-api";
import { ApiError, isApiErrorCode, isApiErrorStatus } from "@/lib/api-errors";
import type { ChatThreadWorkspaceStateRead } from "@/lib/api-client/types.gen";
import {
  updateChatThreadWorkspaceStateForApi,
  type ChatThreadWorkspaceStateUpdateForApi,
} from "@/lib/chat-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import { logApiError } from "@/lib/frontend-logger";
import { patchCachedChatThreadWorkspaceState } from "@/lib/thread-list-cache";
import {
  isValidWorkspacePageNumber,
  useWorkspaceStateStore,
} from "@/lib/workspace-state-store";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";

const THREAD_WORKSPACE_PATCH_DEBOUNCE_MS = 400;

interface UseWorkspacePersistenceOptions {
  apiUrl: string;
  closeDocument: (documentId: string) => Promise<void>;
  currentPageByDocument: Record<string, number>;
  hydrationScopeKey: string;
  isWorkspaceHydrated: boolean;
  projectDocuments: DocumentRead[];
  projectId: string;
  seededThreadWorkspacePayload?: {
    payload: ChatThreadWorkspaceStateUpdateForApi;
    scopeKey: string;
  } | null;
  threadId: string | null;
  viewerIdentity: Pick<
    ViewerDocumentIdentityResolver,
    "backendDocumentIdForViewerId"
  >;
  viewerState: ViewerState;
}

function appendUniqueValidDocumentId(
  ids: string[],
  documentId: string,
  validDocumentIds: ReadonlySet<string>,
) {
  if (!validDocumentIds.has(documentId) || ids.includes(documentId)) {
    return;
  }
  ids.push(documentId);
}

function workspacePayloadSignature(
  payload: ChatThreadWorkspaceStateUpdateForApi,
): string {
  return JSON.stringify({
    activeDocumentId: payload.activeDocumentId,
    openDocumentIds: payload.openDocumentIds,
    pageByDocumentId: Object.fromEntries(
      Object.entries(payload.pageByDocumentId).sort(([left], [right]) =>
        left.localeCompare(right),
      ),
    ),
  });
}

function workspaceStateWithSchemaVersion(
  state: ChatThreadWorkspaceStateUpdateForApi,
): ChatThreadWorkspaceStateRead {
  return {
    ...state,
    schemaVersion: 1,
  };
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

export function createWorkspacePreferencesFromViewerState({
  currentPageByDocument,
  projectDocuments,
  viewerIdentity,
  viewerState,
}: Omit<
  UseWorkspacePersistenceOptions,
  | "apiUrl"
  | "closeDocument"
  | "hydrationScopeKey"
  | "isWorkspaceHydrated"
  | "projectId"
  | "threadId"
>): ChatThreadWorkspaceStateUpdateForApi {
  const validDocumentIds = new Set(
    projectDocuments.map((document) => document.id),
  );
  const openDocumentIds: string[] = [];

  for (const viewerDocumentId of viewerState.openDocumentIds) {
    const documentId =
      viewerIdentity.backendDocumentIdForViewerId(viewerDocumentId);
    if (!documentId) continue;
    appendUniqueValidDocumentId(openDocumentIds, documentId, validDocumentIds);
  }

  const openDocumentIdSet = new Set(openDocumentIds);
  const resolvedActiveDocumentId = viewerState.activeDocumentId
    ? viewerIdentity.backendDocumentIdForViewerId(viewerState.activeDocumentId)
    : null;
  const activeDocumentId =
    resolvedActiveDocumentId && openDocumentIdSet.has(resolvedActiveDocumentId)
      ? resolvedActiveDocumentId
      : (openDocumentIds[0] ?? null);
  const pageByDocumentId: Record<string, number> = {};

  for (const [viewerDocumentId, pageNumber] of Object.entries(
    currentPageByDocument,
  )) {
    const documentId =
      viewerIdentity.backendDocumentIdForViewerId(viewerDocumentId);
    if (
      documentId &&
      openDocumentIdSet.has(documentId) &&
      isValidWorkspacePageNumber(pageNumber)
    ) {
      pageByDocumentId[documentId] = pageNumber;
    }
  }

  return {
    openDocumentIds,
    activeDocumentId,
    pageByDocumentId,
  };
}

export function useWorkspacePersistence({
  apiUrl,
  closeDocument,
  currentPageByDocument,
  hydrationScopeKey,
  isWorkspaceHydrated,
  projectDocuments,
  projectId,
  seededThreadWorkspacePayload = null,
  threadId,
  viewerIdentity,
  viewerState,
}: UseWorkspacePersistenceOptions) {
  const queryClient = useQueryClient();
  const syncProjectWorkspacePreferences = useWorkspaceStateStore(
    (state) => state.syncProjectWorkspacePreferences,
  );
  const lastSentThreadPayloadRef = useRef<{
    scopeKey: string;
    signature: string;
  } | null>(null);
  const rejectedThreadPayloadRef = useRef<{
    scopeKey: string;
    signature: string;
  } | null>(null);
  const disabledThreadPatchScopeRef = useRef<string | null>(null);

  useEffect(() => {
    if (!projectId || !isWorkspaceHydrated || threadId) {
      return;
    }

    syncProjectWorkspacePreferences(
      projectId,
      createWorkspacePreferencesFromViewerState({
        currentPageByDocument,
        projectDocuments,
        viewerIdentity,
        viewerState,
      }),
    );
  }, [
    currentPageByDocument,
    isWorkspaceHydrated,
    projectDocuments,
    projectId,
    syncProjectWorkspacePreferences,
    threadId,
    viewerIdentity,
    viewerState,
  ]);

  useEffect(() => {
    if (
      !threadId ||
      !seededThreadWorkspacePayload ||
      seededThreadWorkspacePayload.scopeKey !== hydrationScopeKey
    ) {
      return;
    }

    lastSentThreadPayloadRef.current = {
      scopeKey: seededThreadWorkspacePayload.scopeKey,
      signature: workspacePayloadSignature(
        seededThreadWorkspacePayload.payload,
      ),
    };
    rejectedThreadPayloadRef.current = null;
  }, [hydrationScopeKey, seededThreadWorkspacePayload, threadId]);

  useEffect(() => {
    if (
      !apiUrl ||
      !projectId ||
      !threadId ||
      !isWorkspaceHydrated ||
      disabledThreadPatchScopeRef.current === hydrationScopeKey
    ) {
      return;
    }

    const payload = createWorkspacePreferencesFromViewerState({
      currentPageByDocument,
      projectDocuments,
      viewerIdentity,
      viewerState,
    }) satisfies ChatThreadWorkspaceStateUpdateForApi;
    const signature = workspacePayloadSignature(payload);
    if (
      lastSentThreadPayloadRef.current?.scopeKey === hydrationScopeKey &&
      lastSentThreadPayloadRef.current.signature === signature
    ) {
      return;
    }
    if (
      rejectedThreadPayloadRef.current?.scopeKey === hydrationScopeKey &&
      rejectedThreadPayloadRef.current.signature === signature
    ) {
      return;
    }

    let cancelled = false;
    const timer = window.setTimeout(() => {
      void (async () => {
        try {
          const workspaceState = await updateChatThreadWorkspaceStateForApi(
            apiUrl,
            threadId,
            payload,
          );
          if (cancelled) {
            return;
          }
          lastSentThreadPayloadRef.current = {
            scopeKey: hydrationScopeKey,
            signature,
          };
          rejectedThreadPayloadRef.current = null;
          patchCachedChatThreadWorkspaceState(
            queryClient,
            { apiUrl, projectId },
            threadId,
            workspaceState,
          );
        } catch (error) {
          if (cancelled) {
            return;
          }
          logApiError("Failed to update thread workspace", error);
          if (!isRecoverableWorkspacePatchError(error)) {
            return;
          }
          rejectedThreadPayloadRef.current = {
            scopeKey: hydrationScopeKey,
            signature,
          };
          if (isApiErrorStatus(error, 404)) {
            disabledThreadPatchScopeRef.current = hydrationScopeKey;
          }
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
            logApiError(
              "Failed to reconcile rejected thread workspace",
              closeError,
            );
          }
          toast.message("Some PDFs were removed from this thread workspace.", {
            description:
              "The server rejected stale or unavailable document references.",
          });
        }
      })();
    }, THREAD_WORKSPACE_PATCH_DEBOUNCE_MS);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    apiUrl,
    closeDocument,
    currentPageByDocument,
    hydrationScopeKey,
    isWorkspaceHydrated,
    projectDocuments,
    projectId,
    queryClient,
    threadId,
    viewerIdentity,
    viewerState,
  ]);
}

export { workspaceStateWithSchemaVersion };
