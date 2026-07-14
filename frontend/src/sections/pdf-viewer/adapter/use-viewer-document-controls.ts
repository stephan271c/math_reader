import { useCallback, type RefObject } from "react";

import type { ViewerState } from "@/lib/pdf/viewer-state";
import type { DocumentManagerCapability } from "./embedpdf-capabilities";
import { syncFromManagerSafely } from "./pdf-open-helpers";

interface UseViewerDocumentControlsOptions {
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  closeViewerDocument: (documentId: string) => Promise<boolean>;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  getViewerState: () => ViewerState;
  refreshViewerStateFromManager: () => void;
  setAdapterActiveDocument: (documentId: string | null) => void;
}

export function useViewerDocumentControls({
  bufferCacheRef,
  closeViewerDocument,
  docManagerRef,
  getViewerState,
  refreshViewerStateFromManager,
  setAdapterActiveDocument,
}: UseViewerDocumentControlsOptions) {
  const activateDocument = useCallback(
    (documentId: string) => {
      const docManager = docManagerRef.current;
      if (!docManager || !docManager.isDocumentOpen(documentId)) {
        return;
      }
      docManager.setActiveDocument(documentId);
      setAdapterActiveDocument(documentId);
      syncFromManagerSafely(refreshViewerStateFromManager);
    },
    [docManagerRef, refreshViewerStateFromManager, setAdapterActiveDocument],
  );

  const closeDocument = useCallback(
    async (documentId: string) => {
      const closeStarted = await closeViewerDocument(documentId);
      if (closeStarted) {
        bufferCacheRef.current.delete(documentId);
      }
    },
    [bufferCacheRef, closeViewerDocument],
  );

  const isDocumentOpen = useCallback(
    (documentId: string) =>
      getViewerState().openDocumentIds.includes(documentId),
    [getViewerState],
  );

  return {
    activateDocument,
    closeDocument,
    isDocumentOpen,
  };
}
