import { useCallback, useMemo } from "react";

import {
  activeViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { ViewerDocumentIdentityResolver } from "./pdf-viewer-document-identity";
import type { PdfCurrentContextValue } from "./pdf-current-context";

export function usePdfCurrentContextController({
  getCurrentPageByDocument,
  getViewerState,
  viewerIdentity,
}: {
  getCurrentPageByDocument: () => Record<string, number>;
  getViewerState: () => ViewerState;
  viewerIdentity: ViewerDocumentIdentityResolver;
}): PdfCurrentContextValue {
  const getCurrentPdfContext = useCallback(() => {
    const currentViewerState = getViewerState();
    const activeDocument = activeViewerDocumentSnapshot(currentViewerState);
    const activeDocumentId = currentViewerState.activeDocumentId;
    const currentPdfDocumentId =
      activeDocumentId !== null && activeDocument
        ? viewerIdentity.backendDocumentIdForViewerId(activeDocumentId)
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
    getViewerState,
    viewerIdentity,
  ]);

  return useMemo(
    () => ({ getCurrentPdfContext }),
    [getCurrentPdfContext],
  );
}
