import { useCallback, type RefObject } from "react";

import type { ViewerState } from "@/lib/pdf/viewer-state";
import type { DocumentManagerCapability } from "./embedpdf-capabilities";
import { syncFromManagerSafely } from "./pdf-open-helpers";

interface UseViewerDocumentControlsOptions {
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  closeViewerDocument: (documentId: string) => Promise<boolean>;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  getCurrentPageByDocument: () => Readonly<Record<string, number>>;
  getViewerState: () => ViewerState;
  refreshViewerStateFromManager: () => void;
  restoreDocumentPage: (
    documentId: string,
    pageNumber: number,
  ) => Promise<void>;
  setAdapterActiveDocument: (documentId: string | null) => void;
}

export function useViewerDocumentControls({
  bufferCacheRef,
  closeViewerDocument,
  docManagerRef,
  getCurrentPageByDocument,
  getViewerState,
  refreshViewerStateFromManager,
  restoreDocumentPage,
  setAdapterActiveDocument,
}: UseViewerDocumentControlsOptions) {
  const activateDocument = useCallback(
    (documentId: string) => {
      const docManager = docManagerRef.current;
      if (!docManager || !docManager.isDocumentOpen(documentId)) {
        return;
      }
      const currentPage = getCurrentPageByDocument()[documentId];
      if (currentPage !== undefined) {
        void restoreDocumentPage(documentId, currentPage).catch(() => {
          // Activation still succeeds when EmbedPDF rejects a best-effort page restore.
        });
      }
      docManager.setActiveDocument(documentId);
      setAdapterActiveDocument(documentId);
      syncFromManagerSafely(refreshViewerStateFromManager);
    },
    [
      docManagerRef,
      getCurrentPageByDocument,
      refreshViewerStateFromManager,
      restoreDocumentPage,
      setAdapterActiveDocument,
    ],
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
