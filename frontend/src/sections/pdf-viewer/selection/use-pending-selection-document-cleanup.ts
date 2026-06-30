import { useEffect } from "react";

import type { PendingSelection } from "@/lib/chat-scope";
import {
  openViewerDocumentIdForBackendId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";

export function usePendingSelectionDocumentCleanup({
  clearPendingSelection,
  localUploadBackendDocumentIds,
  pendingSelection,
  viewerState,
}: {
  clearPendingSelection: () => void;
  localUploadBackendDocumentIds: Record<string, string>;
  pendingSelection: PendingSelection | null;
  viewerState: ViewerState;
}) {
  useEffect(() => {
    if (!pendingSelection) {
      return;
    }

    const identity = pendingSelection.identity;
    const isSelectionDocumentOpen =
      identity.type === "backend"
        ? !!openViewerDocumentIdForBackendId(
            viewerState,
            identity.backendDocumentId,
            { localUploadBackendDocumentIds },
          )
        : viewerState.openDocumentIds.includes(identity.viewerDocumentId);
    if (!isSelectionDocumentOpen) {
      clearPendingSelection();
    }
  }, [
    clearPendingSelection,
    localUploadBackendDocumentIds,
    pendingSelection,
    viewerState,
  ]);
}
