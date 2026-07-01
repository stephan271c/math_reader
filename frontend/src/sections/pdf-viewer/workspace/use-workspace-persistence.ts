import { useEffect } from "react";

import type { DocumentRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import {
  isValidWorkspacePageNumber,
  useWorkspaceStateStore,
  type ProjectWorkspacePreferences,
} from "@/lib/workspace-state-store";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";

interface UseWorkspacePersistenceOptions {
  currentPageByDocument: Record<string, number>;
  isWorkspaceHydrated: boolean;
  projectDocuments: DocumentRead[];
  projectId: string;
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

export function createWorkspacePreferencesFromViewerState({
  currentPageByDocument,
  projectDocuments,
  viewerIdentity,
  viewerState,
}: Omit<
  UseWorkspacePersistenceOptions,
  "isWorkspaceHydrated" | "projectId"
>): ProjectWorkspacePreferences {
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
  currentPageByDocument,
  isWorkspaceHydrated,
  projectDocuments,
  projectId,
  viewerIdentity,
  viewerState,
}: UseWorkspacePersistenceOptions) {
  const syncProjectWorkspacePreferences = useWorkspaceStateStore(
    (state) => state.syncProjectWorkspacePreferences,
  );

  useEffect(() => {
    if (!projectId || !isWorkspaceHydrated) {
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
    viewerIdentity,
    viewerState,
  ]);
}
