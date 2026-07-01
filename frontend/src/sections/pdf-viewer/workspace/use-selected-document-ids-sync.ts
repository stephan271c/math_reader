import { useEffect } from "react";

import type { ViewerState } from "@/lib/pdf-viewer-state";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";

function documentIdsEqual(left: readonly string[], right: readonly string[]) {
  return (
    left.length === right.length &&
    left.every((documentId, index) => documentId === right[index])
  );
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
    "projectSelectionDocumentIdForViewerId"
  >;
  viewerState: ViewerState;
}) {
  useEffect(() => {
    if (!isWorkspaceHydrated) {
      return;
    }

    const resolvedIds = viewerState.openDocumentIds.map((viewerDocumentId) =>
      viewerIdentity.projectSelectionDocumentIdForViewerId(viewerDocumentId),
    );
    if (documentIdsEqual(selectedDocumentIds, resolvedIds)) {
      return;
    }
    setSelectedDocumentIds(resolvedIds);
  }, [
    isWorkspaceHydrated,
    selectedDocumentIds,
    setSelectedDocumentIds,
    viewerIdentity,
    viewerState,
  ]);
}
