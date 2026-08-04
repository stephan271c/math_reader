import { useEffect } from "react";

import type { ViewerState } from "@/lib/pdf/viewer-state";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";

function documentIdsEqual(left: readonly string[], right: readonly string[]) {
  return (
    left.length === right.length &&
    left.every((documentId, index) => documentId === right[index])
  );
}

function appendUniqueDocumentId(documentIds: string[], documentId: string) {
  if (!documentIds.includes(documentId)) {
    documentIds.push(documentId);
  }
}

export function useSelectedDocumentIdsSync({
  isWorkspaceHydrated,
  selectedDocumentIds,
  setSelectedDocumentIds,
  viewerIdentity,
  viewerState,
}: {
  isWorkspaceHydrated: boolean;
  selectedDocumentIds: string[];
  setSelectedDocumentIds: (documentIds: string[]) => void;
  viewerIdentity: Pick<
    ViewerDocumentIdentityResolver,
    "backendDocumentIdForViewerId"
  >;
  viewerState: ViewerState;
}) {
  const { openDocumentIds } = viewerState;

  useEffect(() => {
    if (!isWorkspaceHydrated) {
      return;
    }

    const resolvedIds: string[] = [];
    for (const viewerDocumentId of openDocumentIds) {
      const backendDocumentId =
        viewerIdentity.backendDocumentIdForViewerId(viewerDocumentId);
      if (backendDocumentId) {
        appendUniqueDocumentId(resolvedIds, backendDocumentId);
      }
    }
    if (documentIdsEqual(selectedDocumentIds, resolvedIds)) {
      return;
    }
    setSelectedDocumentIds(resolvedIds);
  }, [
    isWorkspaceHydrated,
    openDocumentIds,
    selectedDocumentIds,
    setSelectedDocumentIds,
    viewerIdentity,
  ]);
}
