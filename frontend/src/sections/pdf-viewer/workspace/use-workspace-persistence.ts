import { useEffect, useRef } from "react";

import type { DocumentRead } from "@/lib/backend-api";
import type { ChatThreadWorkspaceStateUpdateForApi } from "@/lib/chat-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import { useUpdateChatThreadWorkspaceState } from "@/hooks/use-server-state";
import {
  createThreadWorkspacePayloadFromViewerState,
  threadWorkspacePayloadSignature,
} from "@/lib/thread-workspace-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";

const THREAD_WORKSPACE_PATCH_DEBOUNCE_MS = 400;

type ThreadWorkspacePatchErrorResolution = {
  disableThreadPatchForScope?: boolean;
  recoverable: boolean;
};

interface UseWorkspacePersistenceOptions {
  apiUrl: string;
  currentPageByDocument: Record<string, number>;
  hydrationScopeKey: string;
  isWorkspaceHydrated: boolean;
  onThreadWorkspacePatchError?: (input: {
    error: unknown;
    payload: ChatThreadWorkspaceStateUpdateForApi;
    scopeKey: string;
  }) =>
    | Promise<ThreadWorkspacePatchErrorResolution>
    | ThreadWorkspacePatchErrorResolution;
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

function useProjectWorkspacePersistence({
  currentPageByDocument,
  isWorkspaceHydrated,
  projectDocuments,
  projectId,
  threadId,
  viewerIdentity,
  viewerState,
}: Pick<
  UseWorkspacePersistenceOptions,
  | "currentPageByDocument"
  | "isWorkspaceHydrated"
  | "projectDocuments"
  | "projectId"
  | "threadId"
  | "viewerIdentity"
  | "viewerState"
>) {
  const syncProjectWorkspacePreferences = useWorkspaceStateStore(
    (state) => state.syncProjectWorkspacePreferences,
  );

  useEffect(() => {
    if (!projectId || !isWorkspaceHydrated || threadId) {
      return;
    }

    syncProjectWorkspacePreferences(
      projectId,
      createThreadWorkspacePayloadFromViewerState({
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
}

function useThreadWorkspaceAutosave({
  apiUrl,
  currentPageByDocument,
  hydrationScopeKey,
  isWorkspaceHydrated,
  onThreadWorkspacePatchError,
  projectDocuments,
  projectId,
  seededThreadWorkspacePayload = null,
  threadId,
  viewerIdentity,
  viewerState,
}: UseWorkspacePersistenceOptions) {
  const { mutateAsync: updateThreadWorkspaceState } =
    useUpdateChatThreadWorkspaceState();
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
    if (
      !threadId ||
      !seededThreadWorkspacePayload ||
      seededThreadWorkspacePayload.scopeKey !== hydrationScopeKey
    ) {
      return;
    }

    lastSentThreadPayloadRef.current = {
      scopeKey: seededThreadWorkspacePayload.scopeKey,
      signature: threadWorkspacePayloadSignature(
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

    const payload = createThreadWorkspacePayloadFromViewerState({
      currentPageByDocument,
      projectDocuments,
      viewerIdentity,
      viewerState,
    }) satisfies ChatThreadWorkspaceStateUpdateForApi;
    const signature = threadWorkspacePayloadSignature(payload);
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
    const abortController = new AbortController();
    const timer = window.setTimeout(() => {
      void (async () => {
        try {
          await updateThreadWorkspaceState({
            apiUrl,
            threadId,
            workspaceState: payload,
            signal: abortController.signal,
          });
          if (cancelled) {
            return;
          }
          lastSentThreadPayloadRef.current = {
            scopeKey: hydrationScopeKey,
            signature,
          };
          rejectedThreadPayloadRef.current = null;
        } catch (error) {
          if (cancelled || abortController.signal.aborted) {
            return;
          }
          const resolution = await onThreadWorkspacePatchError?.({
            error,
            payload,
            scopeKey: hydrationScopeKey,
          });
          if (!resolution?.recoverable) {
            return;
          }
          rejectedThreadPayloadRef.current = {
            scopeKey: hydrationScopeKey,
            signature,
          };
          if (resolution.disableThreadPatchForScope) {
            disabledThreadPatchScopeRef.current = hydrationScopeKey;
          }
        }
      })();
    }, THREAD_WORKSPACE_PATCH_DEBOUNCE_MS);

    return () => {
      cancelled = true;
      abortController.abort();
      window.clearTimeout(timer);
    };
  }, [
    apiUrl,
    currentPageByDocument,
    hydrationScopeKey,
    isWorkspaceHydrated,
    onThreadWorkspacePatchError,
    projectDocuments,
    projectId,
    threadId,
    updateThreadWorkspaceState,
    viewerIdentity,
    viewerState,
  ]);
}

export function useWorkspacePersistence(
  options: UseWorkspacePersistenceOptions,
) {
  useProjectWorkspacePersistence(options);
  useThreadWorkspaceAutosave(options);
}
