"use client";

import { createContext, use, useMemo, type ReactNode } from "react";

import type { PdfViewerDocumentFacadeValue } from "./pdf-viewer-document-context";
import {
  usePdfAdapterCurrent,
  usePdfAdapterDocument,
} from "./adapter/pdf-viewer-adapter-context";

const PdfViewerDocumentFacadeContext = createContext<
  PdfViewerDocumentFacadeValue | undefined
>(undefined);

export function PdfViewerDocumentFacadeRuntime({
  children,
}: {
  children: ReactNode;
}) {
  const pdfAdapter = usePdfAdapterDocument();
  const pdfAdapterCurrent = usePdfAdapterCurrent();
  const viewerState = useMemo(
    () => ({
      activeDocumentId: pdfAdapter.state.activeViewerDocumentId,
      documents: pdfAdapter.state.openDocuments,
      openDocumentIds: pdfAdapter.state.openViewerDocumentIds,
    }),
    [pdfAdapter.state],
  );
  const documentFacade = useMemo<PdfViewerDocumentFacadeValue>(
    () => ({
      activateDocument: pdfAdapter.actions.activateDocument,
      closeDocument: pdfAdapter.actions.closeDocument,
      currentPageByDocument: pdfAdapter.state.pageByViewerDocumentId,
      getViewerSnapshot: pdfAdapterCurrent.getViewerSnapshot,
      isDocumentOpen: pdfAdapter.actions.isDocumentOpen,
      isReady: pdfAdapter.state.isReady,
      openDocument: pdfAdapter.actions.openDocument,
      openDocumentForHydration: pdfAdapter.actions.openBackendDocument,
      viewerState,
    }),
    [
      pdfAdapter.actions.activateDocument,
      pdfAdapter.actions.closeDocument,
      pdfAdapter.actions.isDocumentOpen,
      pdfAdapter.actions.openDocument,
      pdfAdapter.actions.openBackendDocument,
      pdfAdapterCurrent.getViewerSnapshot,
      pdfAdapter.state.isReady,
      pdfAdapter.state.pageByViewerDocumentId,
      viewerState,
    ],
  );

  return (
    <PdfViewerDocumentFacadeContext.Provider value={documentFacade}>
      {children}
    </PdfViewerDocumentFacadeContext.Provider>
  );
}

export function usePdfViewerDocumentFacadeRuntime() {
  const context = use(PdfViewerDocumentFacadeContext);
  if (!context) {
    throw new Error(
      "usePdfViewerDocumentFacadeRuntime must be used within a PdfViewerDocumentFacadeRuntime",
    );
  }
  return context;
}
