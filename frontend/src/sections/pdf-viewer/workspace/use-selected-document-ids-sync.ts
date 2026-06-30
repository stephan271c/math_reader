import { useEffect } from "react";

import {
  projectSelectionBackendOrLocalViewerDocumentIdForViewerId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";

export function useSelectedDocumentIdsSync({
  isWorkspaceHydrated,
  localUploadBackendDocumentIds,
  selectedDocumentIds,
  setSelectedDocumentIds,
  viewerState,
}: {
  isWorkspaceHydrated: boolean;
  localUploadBackendDocumentIds: Record<string, string>;
  selectedDocumentIds: string[];
  setSelectedDocumentIds: (documentIds: string[]) => void;
  viewerState: ViewerState;
}) {
  useEffect(() => {
    if (
      viewerState.openDocumentIds.length === 0 &&
      !isWorkspaceHydrated &&
      selectedDocumentIds.length > 0
    ) {
      return;
    }

    const resolvedIds = viewerState.openDocumentIds.map((viewerDocumentId) =>
      projectSelectionBackendOrLocalViewerDocumentIdForViewerId(
        viewerState,
        viewerDocumentId,
        { localUploadBackendDocumentIds },
      ),
    );
    setSelectedDocumentIds(resolvedIds);
  }, [
    isWorkspaceHydrated,
    localUploadBackendDocumentIds,
    selectedDocumentIds.length,
    setSelectedDocumentIds,
    viewerState,
  ]);
}
