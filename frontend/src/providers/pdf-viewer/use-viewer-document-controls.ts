import { useCallback, type RefObject } from "react";

import type { ViewerState } from "@/lib/pdf-viewer-state";
import { syncFromManagerSafely } from "./document-open-action-helpers";
import type { DocumentManagerCapability } from "./embedpdf-capabilities";

interface UseViewerDocumentControlsOptions {
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  closeViewerDocument: (documentId: string) => Promise<boolean>;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  setAdapterActiveDocument: (documentId: string | null) => void;
  syncFromManager: () => void;
  viewerStateRef: RefObject<ViewerState>;
}

export function useViewerDocumentControls({
  bufferCacheRef,
  closeViewerDocument,
  docManagerRef,
  setAdapterActiveDocument,
  syncFromManager,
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
      syncFromManagerSafely(syncFromManager);
    },
    [docManagerRef, setAdapterActiveDocument, syncFromManager],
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
