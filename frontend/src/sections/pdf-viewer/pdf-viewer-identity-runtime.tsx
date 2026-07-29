"use client";

import { createContext, use, useMemo, type ReactNode } from "react";

import {
  usePdfAdapterCurrent,
  usePdfAdapterDocument,
} from "./adapter/pdf-viewer-adapter-context";
import {
  PdfViewerDocumentContext,
  type PdfViewerDocumentContextValue,
} from "./pdf-viewer-document-context";
import { useViewerDocumentIdentityController } from "./pdf-viewer-document-identity";
import type { ViewerDocumentIdentityResolver } from "./pdf-viewer-document-identity";
import { usePdfViewerUploadRuntime } from "./upload/pdf-viewer-upload-runtime";

const PdfViewerIdentityContext = createContext<
  ViewerDocumentIdentityResolver | undefined
>(undefined);

export function PdfViewerIdentityRuntime({
  children,
}: {
  children: ReactNode;
}) {
  const pdfAdapter = usePdfAdapterDocument();
  const pdfAdapterCurrent = usePdfAdapterCurrent();
  const uploadRuntime = usePdfViewerUploadRuntime();
  const viewerIdentity = useViewerDocumentIdentityController({
    getViewerState: pdfAdapterCurrent.getViewerState,
    localUploadBackendDocumentIds: uploadRuntime.localUploadBackendDocumentIds,
  });
  const publicViewerIdentity = useMemo(
    () => ({
      backendDocumentIdForViewerId: viewerIdentity.backendDocumentIdForViewerId,
      openViewerDocumentIdForBackendId:
        viewerIdentity.openViewerDocumentIdForBackendId,
    }),
    [viewerIdentity],
  );
  const documentContextValue = useMemo<PdfViewerDocumentContextValue>(
    () => ({
      activateDocument: pdfAdapter.actions.activateDocument,
      closeDocument: pdfAdapter.actions.closeDocument,
      currentPageByDocument: pdfAdapter.snapshot.currentPageByDocument,
      getViewerSnapshot: pdfAdapterCurrent.getViewerSnapshot,
      isDocumentOpen: pdfAdapter.actions.isDocumentOpen,
      openDocument: pdfAdapter.actions.openDocument,
      openDocumentForHydration:
        pdfAdapter.actions.openBackendDocumentForHydration,
      viewerIdentity: publicViewerIdentity,
      viewerState: pdfAdapter.snapshot.viewerState,
    }),
    [
      pdfAdapter.actions.activateDocument,
      pdfAdapter.actions.closeDocument,
      pdfAdapter.actions.isDocumentOpen,
      pdfAdapter.actions.openBackendDocumentForHydration,
      pdfAdapter.actions.openDocument,
      pdfAdapter.snapshot.currentPageByDocument,
      pdfAdapter.snapshot.viewerState,
      pdfAdapterCurrent.getViewerSnapshot,
      publicViewerIdentity,
    ],
  );

  return (
    <PdfViewerIdentityContext.Provider value={viewerIdentity}>
      <PdfViewerDocumentContext.Provider value={documentContextValue}>
        {children}
      </PdfViewerDocumentContext.Provider>
    </PdfViewerIdentityContext.Provider>
  );
}

export function usePdfViewerIdentityRuntime() {
  const context = use(PdfViewerIdentityContext);
  if (!context) {
    throw new Error(
      "usePdfViewerIdentityRuntime must be used within a PdfViewerIdentityRuntime",
    );
  }
  return context;
}
