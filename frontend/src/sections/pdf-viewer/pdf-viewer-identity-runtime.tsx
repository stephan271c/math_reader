"use client";

import { createContext, use, useMemo, type ReactNode } from "react";

import { usePdfViewerAdapter } from "./adapter/pdf-viewer-adapter-context";
import { PdfViewerDocumentProvider } from "./pdf-viewer-document-context";
import { useViewerDocumentIdentityController } from "./pdf-viewer-document-identity";
import type { ViewerDocumentIdentityResolver } from "./pdf-viewer-document-identity";
import { usePdfViewerDocumentFacadeRuntime } from "./pdf-viewer-document-runtime";
import { usePdfViewerUploadRuntime } from "./upload/pdf-viewer-upload-runtime";

const PdfViewerIdentityContext = createContext<
  ViewerDocumentIdentityResolver | undefined
>(undefined);

export function PdfViewerIdentityRuntime({
  children,
}: {
  children: ReactNode;
}) {
  const pdfAdapter = usePdfViewerAdapter();
  const documentFacade = usePdfViewerDocumentFacadeRuntime();
  const uploadRuntime = usePdfViewerUploadRuntime();
  const viewerIdentity = useViewerDocumentIdentityController({
    getViewerState: pdfAdapter.selectors.getViewerState,
    localUploadBackendDocumentIds:
      uploadRuntime.localUploadBackendDocumentIds,
  });
  const publicViewerIdentity = useMemo(
    () => ({
      backendDocumentIdForViewerId:
        viewerIdentity.backendDocumentIdForViewerId,
      openViewerDocumentIdForBackendId:
        viewerIdentity.openViewerDocumentIdForBackendId,
    }),
    [viewerIdentity],
  );
  const documentContextValue = useMemo(
    () => ({
      ...documentFacade,
      viewerIdentity: publicViewerIdentity,
    }),
    [documentFacade, publicViewerIdentity],
  );

  return (
    <PdfViewerIdentityContext.Provider value={viewerIdentity}>
      <PdfViewerDocumentProvider value={documentContextValue}>
        {children}
      </PdfViewerDocumentProvider>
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
