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
import { PdfHydrationTimeoutError } from "@/sections/pdf-viewer/adapter/pdf-adapter-errors";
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
  currentPageByDocument: Readonly<Record<string, number>>;
  getViewerSnapshot: () => PdfWorkspaceHydrationViewerSnapshot;
  hasDocumentIdsQuery: boolean;
  openDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
    signal?: AbortSignal,
  ) => Promise<void>;
  projectDocuments: DocumentRead[];
  projectDocumentsReadyForWorkspaceSync: boolean;
  scope: VisibleWorkspaceScope;
  selectedDocumentIds: string[];
  setSelectedDocumentIds: (input: {
    documentIds: string[];
    visibleScope: VisibleWorkspaceScope;
  }) => void | Promise<void>;
  threadWorkspace: ChatThreadWorkspaceStateForApi | null;
  threadWorkspaceLoaded: boolean;
  viewerIdentity: ViewerDocumentIdentityResolver;
  viewerState: ViewerState;
}

export type PdfWorkspaceSyncState = Readonly<{
  hydratedScope: VisibleWorkspaceScope | null;
  hydrationFailure: PdfWorkspaceHydrationFailureView | null;
}>;

export function usePdfWorkspaceHydrationDesiredState({
  hasDocumentIdsQuery,
  projectDocuments,
  projectDocumentsReadyForWorkspaceSync,
  scope,
  selectedDocumentIds,
  threadWorkspace,
  threadWorkspaceLoaded,
}: Pick<
  UsePdfWorkspaceSyncOptions,
  | "hasDocumentIdsQuery"
  | "projectDocuments"
  | "projectDocumentsReadyForWorkspaceSync"
  | "scope"
  | "selectedDocumentIds"
  | "threadWorkspace"
  | "threadWorkspaceLoaded"
>) {
  const { projectId, threadId } = scope;
  const hasSelectedThread = threadId !== null;
  const persistedWorkspace = useWorkspaceStateStore((state) =>
    hasSelectedThread ? undefined : state.projects[projectId],
  );
  const selectedThreadWorkspace = hasSelectedThread ? threadWorkspace : null;
  const selectedHasDocumentIdsQuery = hasSelectedThread
    ? false
    : hasDocumentIdsQuery;
  const selectedDocumentIdsForHydration = hasSelectedThread
    ? null
    : selectedDocumentIds;
  const projectDocumentsLoadedForHydration =
    projectDocumentsReadyForWorkspaceSync &&
    (!hasSelectedThread || threadWorkspaceLoaded);

  return useMemo(
    () =>
      derivePdfWorkspaceHydrationDesiredState({
        hasDocumentIdsQuery: selectedHasDocumentIdsQuery,
        persistedWorkspace: selectedThreadWorkspace
          ? threadWorkspaceReadToProjectWorkspace(selectedThreadWorkspace)
          : persistedWorkspace,
        projectDocuments,
        projectDocumentsLoaded: projectDocumentsLoadedForHydration,
        scope,
        selectedDocumentIds: selectedDocumentIdsForHydration ?? [],
      }),
    [
      persistedWorkspace,
      projectDocuments,
      projectDocumentsLoadedForHydration,
      scope,
      selectedDocumentIdsForHydration,
      selectedHasDocumentIdsQuery,
      selectedThreadWorkspace,
    ],
  );
}

export function usePdfWorkspaceSync({
  activateDocument,
  currentPageByDocument,
  getViewerSnapshot,
  hasDocumentIdsQuery,
  openDocument,
  projectDocuments,
  projectDocumentsReadyForWorkspaceSync,
  scope,
  selectedDocumentIds,
  setSelectedDocumentIds,
  threadWorkspace,
  threadWorkspaceLoaded,
  viewerIdentity,
  viewerState,
}: UsePdfWorkspaceSyncOptions): PdfWorkspaceSyncState {
  const { projectId, threadId } = scope;
  const hydrationDesiredState = usePdfWorkspaceHydrationDesiredState({
    hasDocumentIdsQuery,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    scope,
    selectedDocumentIds,
    threadWorkspace,
    threadWorkspaceLoaded,
  });
  const setSelectedDocumentIdsForVisibleScope = useCallback(
    (documentIds: string[]) =>
      setSelectedDocumentIds({
        documentIds,
        visibleScope: scope,
      }),
    [scope, setSelectedDocumentIds],
  );
  const reportHydrationFailure = useCallback(
    (failure: PdfWorkspaceHydrationFailure) => {
      const category =
        failure.error instanceof PdfHydrationTimeoutError
          ? `timeout:${failure.error.operation}`
          : "operation-failure";
      logApiError(
        `Failed to hydrate PDF workspace (${failure.type}; ${category})`,
        failure.error,
      );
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
    isWorkspaceHydrated: isWorkspaceHydrated && threadId === null,
    selectedDocumentIds,
    setSelectedDocumentIds: setSelectedDocumentIdsForVisibleScope,
    viewerIdentity,
    viewerState,
  });

  const hydratedScope =
    isWorkspaceHydrated &&
    projectDocumentsReadyForWorkspaceSync &&
    hydrationDesiredState.kind === "target"
      ? hydrationDesiredState.scope
      : null;

  return useMemo(() => {
    const hydrationFailure =
      hydrationDesiredState.kind === "target" &&
      hydrationStatus.status === "failed" &&
      hydrationStatus.targetKey === hydrationDesiredState.targetKey
        ? {
            error: hydrationStatus.error,
            retry: () => retryFailedTarget(hydrationStatus.targetKey),
            targetKey: hydrationStatus.targetKey,
          }
        : null;
    return {
      hydratedScope,
      hydrationFailure,
    };
  }, [
    hydratedScope,
    hydrationDesiredState,
    hydrationStatus,
    retryFailedTarget,
  ]);
}
