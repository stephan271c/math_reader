import { useEffect, type RefObject } from "react";

import type { DocumentRead } from "@/lib/backend-api";
import {
  backendDocumentIdForViewerId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  isValidWorkspacePageNumber,
  useWorkspaceStateStore,
  type PersistedProjectWorkspaceState,
} from "@/lib/workspace-state-store";

interface UseWorkspacePersistenceOptions {
  currentPageByDocument: Record<string, number>;
  hydratedProjectRef: RefObject<string | null>;
  projectDocuments: DocumentRead[];
  projectId: string;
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

export function createWorkspaceSnapshotFromViewerState({
  currentPageByDocument,
  projectDocuments,
  viewerState,
}: Omit<
  UseWorkspacePersistenceOptions,
  "hydratedProjectRef" | "projectId"
>): PersistedProjectWorkspaceState {
  const validDocumentIds = new Set(
    projectDocuments.map((document) => document.id),
  );
  const openDocumentIds: string[] = [];

  for (const viewerDocumentId of viewerState.openDocumentIds) {
    const documentId = backendDocumentIdForViewerId(
      viewerState,
      viewerDocumentId,
    );
    if (!documentId) continue;
    appendUniqueValidDocumentId(
      openDocumentIds,
      documentId,
      validDocumentIds,
    );
  }

  const openDocumentIdSet = new Set(openDocumentIds);
  const resolvedActiveDocumentId = viewerState.activeDocumentId
    ? backendDocumentIdForViewerId(
        viewerState,
        viewerState.activeDocumentId,
      )
    : null;
  const activeDocumentId =
    resolvedActiveDocumentId && openDocumentIdSet.has(resolvedActiveDocumentId)
      ? resolvedActiveDocumentId
      : (openDocumentIds[0] ?? null);
  const pageByDocumentId: Record<string, number> = {};

  for (const [viewerDocumentId, pageNumber] of Object.entries(
    currentPageByDocument,
  )) {
    const documentId = backendDocumentIdForViewerId(
      viewerState,
      viewerDocumentId,
    );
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
    updatedAt: new Date().toISOString(),
  };
}

export function useWorkspacePersistence({
  currentPageByDocument,
  hydratedProjectRef,
  projectDocuments,
  projectId,
  viewerState,
}: UseWorkspacePersistenceOptions) {
  const setProjectWorkspace = useWorkspaceStateStore(
    (state) => state.setProjectWorkspace,
  );

  useEffect(() => {
    if (!projectId || hydratedProjectRef.current !== projectId) {
      return;
    }

    setProjectWorkspace(
      projectId,
      createWorkspaceSnapshotFromViewerState({
        currentPageByDocument,
        projectDocuments,
        viewerState,
      }),
    );
  }, [
    currentPageByDocument,
    hydratedProjectRef,
    projectDocuments,
    projectId,
    setProjectWorkspace,
    viewerState,
  ]);
}
