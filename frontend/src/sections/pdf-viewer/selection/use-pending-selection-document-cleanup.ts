import { useEffect } from "react";

import type { PendingSelectionEntry } from "@/providers/selection";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";

export function usePendingSelectionDocumentCleanup({
  pendingSelections,
  removePendingEntries,
  viewerIdentity,
  viewerState,
}: {
  pendingSelections: PendingSelectionEntry[];
  removePendingEntries: (entries: readonly PendingSelectionEntry[]) => void;
  viewerIdentity: ViewerDocumentIdentityResolver;
  viewerState: ViewerState;
}) {
  const { openDocumentIds } = viewerState;

  useEffect(() => {
    const closedEntries = pendingSelections.filter((entry) => {
      if (entry.needsDocumentRebind) return false;
      const viewerDocumentOpen = openDocumentIds.includes(
        entry.viewerDocumentId,
      );
      const backendDocumentOpen =
        viewerIdentity.openViewerDocumentIdForBackendId(
          entry.backendDocumentId,
        ) !== null;
      return !viewerDocumentOpen && !backendDocumentOpen;
    });
    if (closedEntries.length > 0) {
      removePendingEntries(closedEntries);
    }
  }, [
    openDocumentIds,
    pendingSelections,
    removePendingEntries,
    viewerIdentity,
  ]);
}
