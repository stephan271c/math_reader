import { useMemo } from "react";

import type {
  PdfAdapterActions,
  PdfAdapterState,
} from "./adapter/types";
import type { PdfViewerDocumentContextValue } from "./pdf-viewer-document-context";

export function usePdfViewerDocumentController({
  actions,
  setDocumentCurrentPage,
  state,
}: {
  actions: PdfAdapterActions;
  setDocumentCurrentPage: (documentId: string, pageNumber: number) => void;
  state: PdfAdapterState;
}): PdfViewerDocumentContextValue {
  const viewerState = useMemo(
    () => ({
      activeDocumentId: state.activeViewerDocumentId,
      documents: state.openDocuments,
      openDocumentIds: state.openViewerDocumentIds,
    }),
    [state],
  );

  return useMemo(
    () => ({
      activateDocument: actions.activateDocument,
      closeDocument: actions.closeDocument,
      currentPageByDocument: state.pageByViewerDocumentId,
      isDocumentOpen: actions.isDocumentOpen,
      isReady: state.isReady,
      openDocument: actions.openDocument,
      setDocumentCurrentPage,
      viewerState,
    }),
    [
      actions.activateDocument,
      actions.closeDocument,
      actions.isDocumentOpen,
      actions.openDocument,
      setDocumentCurrentPage,
      state.isReady,
      state.pageByViewerDocumentId,
      viewerState,
    ],
  );
}
