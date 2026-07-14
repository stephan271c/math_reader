import { useEffect } from "react";

import type { PendingSelection } from "@/lib/chat/scope";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";

export function usePendingSelectionDocumentCleanup({
  clearPendingSelection,
  pendingSelection,
  viewerIdentity,
  viewerState,
}: {
  clearPendingSelection: () => void;
  pendingSelection: PendingSelection | null;
  viewerIdentity: ViewerDocumentIdentityResolver;
  viewerState: ViewerState;
}) {
  useEffect(() => {
    if (!pendingSelection) {
      return;
    }

    const identity = pendingSelection.identity;
    const isSelectionDocumentOpen =
      identity.type === "backend"
        ? viewerIdentity.isBackendDocumentOpen(identity.backendDocumentId)
        : viewerState.openDocumentIds.includes(identity.viewerDocumentId);
    if (!isSelectionDocumentOpen) {
      clearPendingSelection();
    }
  }, [
    clearPendingSelection,
    pendingSelection,
    viewerIdentity,
    viewerState,
  ]);
}
