import { useCallback, useMemo } from "react";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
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
  useRequiredProjectDocumentSummaries,
} from "./use-project-document-hydration";
import { useProjectWorkspacePersistence } from "./use-project-workspace-persistence";
import { useSelectedDocumentIdsSync } from "./use-selected-document-ids-sync";

interface UsePdfWorkspaceSyncOptions {
  activateDocument: (documentId: string) => void;
  apiUrl: string;
  currentPageByDocument: Readonly<Record<string, number>>;
  getViewerSnapshot: () => PdfWorkspaceHydrationViewerSnapshot;
  hasDocumentIdsQuery: boolean;
  openDocument: (
    document: ProjectDocumentSummaryRead,
    options?: OpenDocumentOptions,
    signal?: AbortSignal,
  ) => Promise<void>;
  projectDocuments: ProjectDocumentSummaryRead[];
  projectDocumentListReady: boolean;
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
  restoredWorkspaceScope: VisibleWorkspaceScope | null;
  hydrationFailure: PdfWorkspaceHydrationFailureView | null;
}>;

export function usePdfWorkspaceHydrationDesiredState({
  apiUrl,
  hasDocumentIdsQuery,
  projectDocuments,
  projectDocumentListReady,
  scope,
  selectedDocumentIds,
  threadWorkspace,
  threadWorkspaceLoaded,
}: Pick<
  UsePdfWorkspaceSyncOptions,
  | "apiUrl"
  | "hasDocumentIdsQuery"
  | "projectDocuments"
  | "projectDocumentListReady"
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
  const hydrationWorkspace = selectedThreadWorkspace
    ? threadWorkspaceReadToProjectWorkspace(selectedThreadWorkspace)
    : persistedWorkspace;
  const baseDocumentsLoaded =
    projectDocumentListReady && (!hasSelectedThread || threadWorkspaceLoaded);
  const requiredSummaries = useRequiredProjectDocumentSummaries({
    apiUrl,
    enabled: baseDocumentsLoaded,
    hasDocumentIdsQuery: selectedHasDocumentIdsQuery,
    persistedWorkspace: hydrationWorkspace,
    projectDocuments,
    scope,
    selectedDocumentIds: selectedDocumentIdsForHydration ?? [],
  });
  const projectDocumentsLoadedForHydration =
    baseDocumentsLoaded && requiredSummaries.settled;

  const desiredState = useMemo(
    () =>
      derivePdfWorkspaceHydrationDesiredState({
        hasDocumentIdsQuery: selectedHasDocumentIdsQuery,
        persistedWorkspace: hydrationWorkspace,
        projectDocuments: requiredSummaries.projectDocuments,
        projectDocumentsLoaded: projectDocumentsLoadedForHydration,
        scope,
        selectedDocumentIds: selectedDocumentIdsForHydration ?? [],
      }),
    [
      hydrationWorkspace,
      projectDocumentsLoadedForHydration,
      requiredSummaries.projectDocuments,
      scope,
      selectedDocumentIdsForHydration,
      selectedHasDocumentIdsQuery,
    ],
  );
  return {
    desiredState,
    summaryLookupFailure: requiredSummaries.failure,
  };
}

export function usePdfWorkspaceSync({
  activateDocument,
  apiUrl,
  currentPageByDocument,
  getViewerSnapshot,
  hasDocumentIdsQuery,
  openDocument,
  projectDocuments,
  projectDocumentListReady,
  scope,
  selectedDocumentIds,
  setSelectedDocumentIds,
  threadWorkspace,
  threadWorkspaceLoaded,
  viewerIdentity,
  viewerState,
}: UsePdfWorkspaceSyncOptions): PdfWorkspaceSyncState {
  const { projectId, threadId } = scope;
  const { desiredState: hydrationDesiredState, summaryLookupFailure } =
    usePdfWorkspaceHydrationDesiredState({
      apiUrl,
      hasDocumentIdsQuery,
      projectDocuments,
      projectDocumentListReady,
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
  const isWorkspaceRestored = Boolean(
    hydrationDesiredState.kind === "target" &&
    hydrationStatus.status === "hydrated" &&
    hydrationStatus.targetKey === hydrationDesiredState.targetKey,
  );

  useProjectWorkspacePersistence({
    currentPageByDocument,
    isWorkspaceRestored: isWorkspaceRestored && projectDocumentListReady,
    projectDocuments,
    projectId,
    viewerIdentity,
    viewerState,
  });

  useSelectedDocumentIdsSync({
    isWorkspaceRestored: isWorkspaceRestored && threadId === null,
    selectedDocumentIds,
    setSelectedDocumentIds: setSelectedDocumentIdsForVisibleScope,
    viewerIdentity,
    viewerState,
  });

  const restoredWorkspaceScope =
    isWorkspaceRestored &&
    projectDocumentListReady &&
    hydrationDesiredState.kind === "target"
      ? hydrationDesiredState.scope
      : null;

  return useMemo(() => {
    const hydrationFailure =
      summaryLookupFailure ??
      (hydrationDesiredState.kind === "target" &&
      hydrationStatus.status === "failed" &&
      hydrationStatus.targetKey === hydrationDesiredState.targetKey
        ? {
            error: hydrationStatus.error,
            retry: () => retryFailedTarget(hydrationStatus.targetKey),
            targetKey: hydrationStatus.targetKey,
          }
        : null);
    return {
      restoredWorkspaceScope,
      hydrationFailure,
    };
  }, [
    restoredWorkspaceScope,
    hydrationDesiredState,
    hydrationStatus,
    retryFailedTarget,
    summaryLookupFailure,
  ]);
}
