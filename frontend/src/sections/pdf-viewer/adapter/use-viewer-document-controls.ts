import { useCallback, type RefObject } from "react";

import type { ViewerState } from "@/lib/pdf-viewer-state";
import type { DocumentManagerCapability } from "./embedpdf-capabilities";
import { syncFromManagerSafely } from "./pdf-open-helpers";

interface UseViewerDocumentControlsOptions {
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  closeViewerDocument: (documentId: string) => Promise<boolean>;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  refreshViewerStateFromManager: () => void;
  setAdapterActiveDocument: (documentId: string | null) => void;
  viewerStateRef: RefObject<ViewerState>;
}

export function useViewerDocumentControls({
  bufferCacheRef,
  closeViewerDocument,
  docManagerRef,
  refreshViewerStateFromManager,
  setAdapterActiveDocument,
  viewerStateRef,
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
      viewerStateRef.current.openDocumentIds.includes(documentId),
    [viewerStateRef],
  );

  return {
    activateDocument,
    closeDocument,
    isDocumentOpen,
  };
}
