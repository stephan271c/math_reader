import { useEffect, useMemo, useState } from "react";

import type { DocumentRead } from "@/lib/api/backend";
import type { ChatThreadWorkspaceStateUpdateForApi } from "@/lib/api/chat";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import { useUpdateChatThreadWorkspaceState } from "@/hooks/use-server-state";
import { logApiError } from "@/lib/frontend-logger";
import { createThreadWorkspacePayloadFromViewerState } from "@/lib/workspace/thread-state";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import {
  ThreadWorkspacePersistenceWriter,
  type ThreadWorkspaceOrdinaryFailure,
  type ThreadWorkspacePatchErrorResolution,
  type ThreadWorkspacePersistencePorts,
  type ThreadWorkspacePersistenceScope,
} from "./thread-workspace-persistence-writer";

const browserClock = {
  cancel: (timer: number) => window.clearTimeout(timer),
  schedule: (callback: () => void, delayMs: number) =>
    window.setTimeout(callback, delayMs),
};

function reportThreadWorkspaceOrdinaryFailure({
  error,
}: ThreadWorkspaceOrdinaryFailure): void {
  logApiError("Failed to update thread workspace", error);
}

interface UseWorkspacePersistenceOptions {
  apiUrl: string;
  currentPageByDocument: Readonly<Record<string, number>>;
  hydrationScopeKey: string;
  isWorkspaceHydrated: boolean;
  onThreadWorkspacePatchError?: (input: {
    error: unknown;
    isCurrent: () => boolean;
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
  const { installThreadWorkspaceState, updateThreadWorkspaceState } =
    useUpdateChatThreadWorkspaceState();
  const ports = useMemo<ThreadWorkspacePersistencePorts>(
    () => ({
      clock: browserClock,
      installCache: ({ scope, workspaceState }) => {
        installThreadWorkspaceState({
          apiUrl: scope.apiUrl,
          threadId: scope.threadId,
          workspaceState,
        });
      },
      logError: logApiError,
      patch: ({ payload, scope, signal }) =>
        updateThreadWorkspaceState({
          apiUrl: scope.apiUrl,
          signal,
          threadId: scope.threadId,
          workspaceState: payload,
        }),
      reportOrdinaryFailure: reportThreadWorkspaceOrdinaryFailure,
      resolveRecoverableError: ({ error, isCurrent, payload, scope }) =>
        onThreadWorkspacePatchError?.({
          error,
          isCurrent,
          payload,
          scopeKey: scope.hydrationScopeKey,
        }) ?? { recoverable: false },
    }),
    [
      installThreadWorkspaceState,
      onThreadWorkspacePatchError,
      updateThreadWorkspaceState,
    ],
  );
  const [writer] = useState(() => new ThreadWorkspacePersistenceWriter(ports));

  useEffect(() => {
    writer.reactivate();
    return writer.dispose;
  }, [writer]);

  useEffect(() => {
    writer.updatePorts(ports);
  }, [ports, writer]);

  useEffect(() => {
    const scope: ThreadWorkspacePersistenceScope | null =
      apiUrl && projectId && threadId && hydrationScopeKey
        ? { apiUrl, hydrationScopeKey, projectId, threadId }
        : null;
    const seededPayload =
      scope &&
      seededThreadWorkspacePayload?.scopeKey === scope.hydrationScopeKey
        ? seededThreadWorkspacePayload.payload
        : undefined;
    writer.setScope(scope, seededPayload);
  }, [
    apiUrl,
    hydrationScopeKey,
    projectId,
    seededThreadWorkspacePayload,
    threadId,
    writer,
  ]);

  useEffect(() => {
    if (!apiUrl || !projectId || !threadId || !isWorkspaceHydrated) return;

    const payload = createThreadWorkspacePayloadFromViewerState({
      currentPageByDocument,
      projectDocuments,
      viewerIdentity,
      viewerState,
    }) satisfies ChatThreadWorkspaceStateUpdateForApi;
    writer.offerPayload(payload);
  }, [
    apiUrl,
    currentPageByDocument,
    hydrationScopeKey,
    isWorkspaceHydrated,
    projectDocuments,
    projectId,
    threadId,
    viewerIdentity,
    viewerState,
    writer,
  ]);
}

export function useWorkspacePersistence(
  options: UseWorkspacePersistenceOptions,
) {
  useProjectWorkspacePersistence(options);
  useThreadWorkspaceAutosave(options);
}
