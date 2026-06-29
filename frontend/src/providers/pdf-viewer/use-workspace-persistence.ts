import { useEffect, type RefObject } from "react";

import type { DocumentRead } from "@/lib/backend-api";
import {
  backendDocumentIdForViewerId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  isValidWorkspacePageNumber,
  useWorkspaceStateStore,
  type ProjectWorkspacePreferences,
} from "@/lib/workspace-state-store";

interface UseWorkspacePersistenceOptions {
  currentPageByDocument: Record<string, number>;
  hydratedProjectRef: RefObject<string | null>;
  localUploadBackendDocumentIds?: Record<string, string>;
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

export function createWorkspacePreferencesFromViewerState({
  currentPageByDocument,
  localUploadBackendDocumentIds = {},
  projectDocuments,
  viewerState,
}: Omit<
  UseWorkspacePersistenceOptions,
  "hydratedProjectRef" | "projectId"
>): ProjectWorkspacePreferences {
  const validDocumentIds = new Set(
    projectDocuments.map((document) => document.id),
  );
  const openDocumentIds: string[] = [];

  for (const viewerDocumentId of viewerState.openDocumentIds) {
    const documentId = backendDocumentIdForViewerId(
      viewerState,
      viewerDocumentId,
      { localUploadBackendDocumentIds },
    );
    if (!documentId) continue;
    appendUniqueValidDocumentId(openDocumentIds, documentId, validDocumentIds);
  }

  const openDocumentIdSet = new Set(openDocumentIds);
  const resolvedActiveDocumentId = viewerState.activeDocumentId
    ? backendDocumentIdForViewerId(viewerState, viewerState.activeDocumentId, {
        localUploadBackendDocumentIds,
      })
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
      { localUploadBackendDocumentIds },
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
  };
}

export function useWorkspacePersistence({
  currentPageByDocument,
  hydratedProjectRef,
  localUploadBackendDocumentIds,
  projectDocuments,
  projectId,
  viewerState,
}: UseWorkspacePersistenceOptions) {
  const syncProjectWorkspacePreferences = useWorkspaceStateStore(
    (state) => state.syncProjectWorkspacePreferences,
  );

  useEffect(() => {
    if (!projectId || hydratedProjectRef.current !== projectId) {
      return;
    }

    syncProjectWorkspacePreferences(
      projectId,
      createWorkspacePreferencesFromViewerState({
        currentPageByDocument,
        localUploadBackendDocumentIds,
        projectDocuments,
        viewerState,
      }),
    );
  }, [
    currentPageByDocument,
    hydratedProjectRef,
    localUploadBackendDocumentIds,
    projectDocuments,
    projectId,
    syncProjectWorkspacePreferences,
    viewerState,
  ]);
}
