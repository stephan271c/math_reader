import { useCallback, useMemo } from "react";
import type { RefObject } from "react";

import {
  activeViewerDocumentSnapshot,
  backendDocumentIdForViewerId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { PdfCurrentContextValue } from "./pdf-current-context";

export function usePdfCurrentContextController({
  getCurrentPageByDocument,
  getViewerDocuments,
  getViewerState,
  localUploadBackendDocumentIdsRef,
}: {
  getCurrentPageByDocument: () => Record<string, number>;
  getViewerDocuments: () => ViewerState["documents"];
  getViewerState: () => ViewerState;
  localUploadBackendDocumentIdsRef: RefObject<Record<string, string>>;
}): PdfCurrentContextValue {
  const getCurrentPdfContext = useCallback(() => {
    const currentViewerState = getViewerState();
    const activeDocument = activeViewerDocumentSnapshot(currentViewerState);
    const activeDocumentId = currentViewerState.activeDocumentId;
    const currentPdfDocumentId =
      activeDocumentId !== null && activeDocument
        ? backendDocumentIdForViewerId(
            { documents: getViewerDocuments() },
            activeDocumentId,
            {
              localUploadBackendDocumentIds:
                localUploadBackendDocumentIdsRef.current,
            },
          )
        : null;
    const currentPdfPageNumber =
      activeDocumentId !== null
        ? (getCurrentPageByDocument()[activeDocumentId] ?? null)
        : null;

    return {
      currentPdfName: activeDocument?.name ?? null,
      currentPdfDocumentId,
      currentPdfPage:
        currentPdfDocumentId && currentPdfPageNumber
          ? {
              document_id: currentPdfDocumentId,
              page_index: currentPdfPageNumber - 1,
              page_number: currentPdfPageNumber,
            }
          : null,
    };
  }, [
    getCurrentPageByDocument,
    getViewerDocuments,
    getViewerState,
    localUploadBackendDocumentIdsRef,
  ]);

  return useMemo(
    () => ({ getCurrentPdfContext }),
    [getCurrentPdfContext],
  );
}
