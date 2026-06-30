import { useEffect, type RefObject } from "react";

import {
  projectSelectionBackendOrLocalViewerDocumentIdForViewerId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";

export function useSelectedDocumentIdsSync({
  hydratedProjectRef,
  localUploadBackendDocumentIds,
  projectId,
  selectedDocumentIds,
  setSelectedDocumentIds,
  viewerState,
}: {
  hydratedProjectRef: RefObject<string | null>;
  localUploadBackendDocumentIds: Record<string, string>;
  projectId: string;
  selectedDocumentIds: string[];
  setSelectedDocumentIds: (documentIds: string[]) => void;
  viewerState: ViewerState;
}) {
  useEffect(() => {
    if (
      viewerState.openDocumentIds.length === 0 &&
      hydratedProjectRef.current !== projectId &&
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
    hydratedProjectRef,
    localUploadBackendDocumentIds,
    projectId,
    selectedDocumentIds.length,
    setSelectedDocumentIds,
    viewerState,
  ]);
}
