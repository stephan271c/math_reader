import { useEffect, useMemo, useState, useSyncExternalStore } from "react";

import type { DocumentRead } from "@/lib/api/backend";
import {
  filterProjectWorkspaceDocuments,
  type PersistedProjectWorkspaceState,
} from "@/lib/workspace/state-store";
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
  apiUrl,
  hasDocumentIdsQuery,
  hydrationScopeKey,
  persistedWorkspace,
  projectDocuments,
  projectDocumentsLoaded,
  projectId,
  reconcileOpenDocuments,
  selectedDocumentIds,
  threadId,
}: {
  apiUrl: string;
  hasDocumentIdsQuery: boolean;
  hydrationScopeKey: string;
  persistedWorkspace: PersistedProjectWorkspaceState | undefined;
  projectDocuments: DocumentRead[];
  projectDocumentsLoaded: boolean;
  projectId: string;
  reconcileOpenDocuments?: boolean;
  selectedDocumentIds: string[];
  threadId: string | null;
}): PdfWorkspaceHydrationDesiredState {
  if (!projectDocumentsLoaded) {
    return { kind: "pending", hydrationScopeKey };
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
  const closeExtraViewerDocuments = reconcileOpenDocuments ?? threadId !== null;
  // Reconciliation is an admission policy for a semantic hydration target, not
  // part of its identity. Viewer changes after hydration must not re-admit the
  // same thread snapshot and reconcile the live working set back to it.
  const targetKey = JSON.stringify({
    apiUrl,
    projectId,
    threadId,
    hydrationScopeKey,
    source,
    desiredDocumentIds: workspace.openDocumentIds,
    desiredActiveDocumentId,
    documents: documents.map(({ document, options }) => ({
      documentId: document.id,
      options,
    })),
  });

  return {
    kind: "target",
    targetKey,
    apiUrl,
    projectId,
    threadId,
    hydrationScopeKey,
    source,
    documents,
    desiredDocumentIds: workspace.openDocumentIds,
    desiredActiveDocumentId,
    closeExtraViewerDocuments,
  };
}

interface UseProjectDocumentHydrationOptions {
  activateDocument: (documentId: string) => void;
  closeDocument: (documentId: string) => Promise<void>;
  desiredState: PdfWorkspaceHydrationDesiredState;
  getViewerSnapshot: () => PdfWorkspaceHydrationViewerSnapshot;
  openDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  reportFailure: (failure: PdfWorkspaceHydrationFailure) => void;
  viewerIdentity: {
    backendDocumentIdForViewerId: (viewerDocumentId: string) => string | null;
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
  closeDocument,
  desiredState,
  getViewerSnapshot,
  openDocument,
  reportFailure,
  viewerIdentity,
}: UseProjectDocumentHydrationOptions): PdfWorkspaceHydrationController {
  const ports = useMemo<PdfWorkspaceHydrationPorts>(
    () => ({
      activateDocument,
      backendDocumentIdForViewerId: viewerIdentity.backendDocumentIdForViewerId,
      closeDocument,
      getViewerSnapshot,
      openDocument,
      openViewerDocumentIdForBackendId:
        viewerIdentity.openViewerDocumentIdForBackendId,
      reportFailure,
    }),
    [
      activateDocument,
      closeDocument,
      getViewerSnapshot,
      openDocument,
      reportFailure,
      viewerIdentity.backendDocumentIdForViewerId,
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
