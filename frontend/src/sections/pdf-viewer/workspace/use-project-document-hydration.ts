import { useEffect, useMemo, useState, useSyncExternalStore } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import { backendClient } from "@/lib/api/client";
import { getProjectDocumentSummaries } from "@/lib/api-client/sdk.gen";
import { queryKeys } from "@/lib/query-keys";
import {
  filterProjectWorkspaceDocuments,
  type PersistedProjectWorkspaceState,
} from "@/lib/workspace/state-store";
import type { VisibleWorkspaceScope } from "@/lib/workspace/visible-scope";
import type { OpenDocumentOptions } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import {
  getPdfWorkspaceHydrationServerSnapshot,
  PdfWorkspaceHydrationCoordinator,
  type PdfWorkspaceHydrationDesiredState,
  type PdfWorkspaceHydrationFailure,
  type PdfWorkspaceHydrationPorts,
  type PdfWorkspaceHydrationStatus,
  type PdfWorkspaceHydrationViewerSnapshot,
} from "./pdf-workspace-hydration-coordinator";

export function derivePdfWorkspaceHydrationDesiredState({
  hasDocumentIdsQuery,
  persistedWorkspace,
  projectDocuments,
  projectDocumentsLoaded,
  scope,
  selectedDocumentIds,
}: {
  hasDocumentIdsQuery: boolean;
  persistedWorkspace: PersistedProjectWorkspaceState | undefined;
  projectDocuments: ProjectDocumentSummaryRead[];
  projectDocumentsLoaded: boolean;
  scope: VisibleWorkspaceScope;
  selectedDocumentIds: string[];
}): PdfWorkspaceHydrationDesiredState {
  const { apiUrl, projectId, threadId } = scope;
  if (!projectDocumentsLoaded) {
    return { kind: "pending", scope };
  }

  const useRouteDocumentIds = threadId === null && hasDocumentIdsQuery;
  const workspace = filterProjectWorkspaceDocuments(
    useRouteDocumentIds
      ? {
          activeDocumentId: selectedDocumentIds.at(-1) ?? null,
          openDocumentIds: selectedDocumentIds,
          pageByDocumentId: {},
          updatedAt: "",
        }
      : persistedWorkspace,
    projectDocuments.map((document) => document.id),
  );
  const documentsById = new Map(
    projectDocuments.map((document) => [document.id, document]),
  );
  const documents = workspace.openDocumentIds.flatMap((documentId) => {
    const document = documentsById.get(documentId);
    if (!document) return [];
    const initialPageNumber = useRouteDocumentIds
      ? undefined
      : workspace.pageByDocumentId[documentId];
    const options: OpenDocumentOptions = {
      autoActivate: false,
      ...(initialPageNumber === undefined ? {} : { initialPageNumber }),
    };
    return [{ document, options }];
  });
  const source = useRouteDocumentIds
    ? "route"
    : threadId
      ? "thread-workspace"
      : "project-workspace";
  const desiredActiveDocumentId = useRouteDocumentIds
    ? (workspace.openDocumentIds.at(-1) ?? null)
    : workspace.activeDocumentId;
  const targetKey = JSON.stringify({
    apiUrl,
    projectId,
    threadId,
    source,
    desiredActiveDocumentId,
    documents: documents.map(({ document, options }) => ({
      documentId: document.id,
      options,
    })),
  });

  return {
    kind: "target",
    targetKey,
    scope,
    source,
    documents,
    desiredActiveDocumentId,
  };
}

const PROJECT_DOCUMENT_SUMMARY_LOOKUP_MAX_IDS = 100;

export function requiredWorkspaceDocumentIds({
  hasDocumentIdsQuery,
  persistedWorkspace,
  selectedDocumentIds,
}: {
  hasDocumentIdsQuery: boolean;
  persistedWorkspace: PersistedProjectWorkspaceState | undefined;
  selectedDocumentIds: readonly string[];
}): string[] {
  const workspaceIds = hasDocumentIdsQuery
    ? [
        ...(selectedDocumentIds.length > 0
          ? [selectedDocumentIds[selectedDocumentIds.length - 1]]
          : []),
        ...selectedDocumentIds,
      ]
    : [
        ...(persistedWorkspace?.activeDocumentId
          ? [persistedWorkspace.activeDocumentId]
          : []),
        ...(persistedWorkspace?.openDocumentIds ?? []),
      ];
  return [...new Set(workspaceIds)].slice(
    0,
    PROJECT_DOCUMENT_SUMMARY_LOOKUP_MAX_IDS,
  );
}

export function missingWorkspaceDocumentIds(
  requiredIds: readonly string[],
  projectDocuments: readonly ProjectDocumentSummaryRead[],
): string[] {
  const loadedIds = new Set(projectDocuments.map((document) => document.id));
  return requiredIds.filter((documentId) => !loadedIds.has(documentId));
}

export function useRequiredProjectDocumentSummaries({
  enabled,
  hasDocumentIdsQuery,
  persistedWorkspace,
  projectDocuments,
  scope,
  selectedDocumentIds,
}: {
  enabled: boolean;
  hasDocumentIdsQuery: boolean;
  persistedWorkspace: PersistedProjectWorkspaceState | undefined;
  projectDocuments: ProjectDocumentSummaryRead[];
  scope: VisibleWorkspaceScope;
  selectedDocumentIds: readonly string[];
}): {
  failure: {
    error: Error;
    retry: () => void;
    targetKey: string;
    title: string;
  } | null;
  projectDocuments: ProjectDocumentSummaryRead[];
  settled: boolean;
} {
  const queryClient = useQueryClient();
  const requiredIds = useMemo(
    () =>
      requiredWorkspaceDocumentIds({
        hasDocumentIdsQuery,
        persistedWorkspace,
        selectedDocumentIds,
      }),
    [hasDocumentIdsQuery, persistedWorkspace, selectedDocumentIds],
  );
  const missingIds = useMemo(
    () => missingWorkspaceDocumentIds(requiredIds, projectDocuments),
    [projectDocuments, requiredIds],
  );
  const summariesQuery = useQuery<ProjectDocumentSummaryRead[], Error>({
    queryKey: queryKeys.projectDocumentSummaries(
      scope.apiUrl,
      scope.projectId,
      missingIds,
    ),
    queryFn: ({ signal }) =>
      getProjectDocumentSummaries({
        client: backendClient(scope.apiUrl),
        body: { document_ids: missingIds },
        path: { project_id: scope.projectId },
        signal,
      }),
    enabled: enabled && Boolean(scope.projectId) && missingIds.length > 0,
    staleTime: Infinity,
  });
  const fetchedSummaries = summariesQuery.data ?? [];
  const effectiveDocuments = useMemo(() => {
    if (fetchedSummaries.length === 0) return projectDocuments;
    const loadedIds = new Set(projectDocuments.map((document) => document.id));
    return [
      ...projectDocuments,
      ...fetchedSummaries.filter((document) => !loadedIds.has(document.id)),
    ];
  }, [fetchedSummaries, projectDocuments]);

  useEffect(() => {
    if (fetchedSummaries.length === 0) return;
    let addedIds: string[] = [];
    queryClient.setQueryData<ProjectDocumentSummaryRead[]>(
      queryKeys.projectDocuments(scope.apiUrl, scope.projectId),
      (current) => {
        const documents = current ?? [];
        const loadedIds = new Set(documents.map((document) => document.id));
        const additions = fetchedSummaries.filter(
          (document) => !loadedIds.has(document.id),
        );
        addedIds = additions.map((document) => document.id);
        return additions.length > 0 ? [...documents, ...additions] : documents;
      },
    );
    if (addedIds.length > 0) {
      queryClient.setQueryData<string[]>(
        queryKeys.projectDocumentHydrationIds(scope.apiUrl, scope.projectId),
        (currentIds = []) => [...new Set([...currentIds, ...addedIds])],
      );
    }
  }, [fetchedSummaries, queryClient, scope.apiUrl, scope.projectId]);

  return {
    failure: summariesQuery.isError
      ? {
          error: summariesQuery.error,
          retry: () => {
            void summariesQuery.refetch();
          },
          targetKey: JSON.stringify([
            scope.apiUrl,
            scope.projectId,
            "required-document-summaries",
            missingIds,
          ]),
          title: "Failed to load required project documents",
        }
      : null,
    projectDocuments: effectiveDocuments,
    settled: missingIds.length === 0 || summariesQuery.isSuccess,
  };
}

interface UseProjectDocumentHydrationOptions {
  activateDocument: (documentId: string) => void;
  desiredState: PdfWorkspaceHydrationDesiredState;
  getViewerSnapshot: () => PdfWorkspaceHydrationViewerSnapshot;
  openDocument: (
    document: ProjectDocumentSummaryRead,
    options?: OpenDocumentOptions,
    signal?: AbortSignal,
  ) => Promise<void>;
  reportFailure: (failure: PdfWorkspaceHydrationFailure) => void;
  viewerIdentity: {
    openViewerDocumentIdForBackendId: (
      backendDocumentId: string,
    ) => string | null;
  };
}

export type PdfWorkspaceHydrationController = Readonly<{
  status: PdfWorkspaceHydrationStatus;
  retryFailedTarget: (expectedTargetKey: string) => boolean;
}>;

export function useProjectDocumentHydration({
  activateDocument,
  desiredState,
  getViewerSnapshot,
  openDocument,
  reportFailure,
  viewerIdentity,
}: UseProjectDocumentHydrationOptions): PdfWorkspaceHydrationController {
  const ports = useMemo<PdfWorkspaceHydrationPorts>(
    () => ({
      activateDocument,
      getViewerSnapshot,
      openDocument,
      openViewerDocumentIdForBackendId:
        viewerIdentity.openViewerDocumentIdForBackendId,
      reportFailure,
    }),
    [
      activateDocument,
      getViewerSnapshot,
      openDocument,
      reportFailure,
      viewerIdentity.openViewerDocumentIdForBackendId,
    ],
  );
  const [coordinator] = useState(
    () => new PdfWorkspaceHydrationCoordinator(ports),
  );
  const snapshot = useSyncExternalStore(
    coordinator.subscribe,
    coordinator.getSnapshot,
    getPdfWorkspaceHydrationServerSnapshot,
  );
  useEffect(() => {
    coordinator.reactivate();
    return coordinator.dispose;
  }, [coordinator]);

  useEffect(() => {
    coordinator.updatePorts(ports);
  }, [coordinator, ports]);

  useEffect(() => {
    coordinator.offerDesiredState(desiredState);
  }, [coordinator, desiredState]);

  return useMemo(
    () => ({
      retryFailedTarget: coordinator.retryFailedTarget,
      status: snapshot,
    }),
    [coordinator.retryFailedTarget, snapshot],
  );
}
