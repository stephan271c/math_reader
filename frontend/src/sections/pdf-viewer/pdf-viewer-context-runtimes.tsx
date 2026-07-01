"use client";

import { type ReactNode } from "react";

import { usePdfViewerAdapter } from "./adapter/pdf-viewer-adapter-context";
import { PdfCurrentProvider } from "./pdf-current-context";
import { usePdfCurrentContextController } from "./pdf-current-context-controller";
import { usePdfViewerDocumentFacadeRuntime } from "./pdf-viewer-document-runtime";
import { usePdfViewerIdentityRuntime } from "./pdf-viewer-identity-runtime";
import { usePdfViewerGeometryController } from "./pdf-viewer-geometry-controller";
import { PdfViewerGeometryProvider } from "./pdf-viewer-geometry-context";

export function PdfViewerGeometryRuntime({
  children,
}: {
  children: ReactNode;
}) {
  const pdfAdapter = usePdfViewerAdapter();
  const documentFacade = usePdfViewerDocumentFacadeRuntime();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const geometryFacade = usePdfViewerGeometryController({
    activeViewerDocumentId: documentFacade.viewerState.activeDocumentId,
    geometry: pdfAdapter.geometry,
    viewerIdentity,
  });

  return (
    <PdfViewerGeometryProvider value={geometryFacade}>
      {children}
    </PdfViewerGeometryProvider>
  );
}

export function PdfCurrentRuntime({ children }: { children: ReactNode }) {
  const pdfAdapter = usePdfViewerAdapter();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const currentPdfFacade = usePdfCurrentContextController({
    getCurrentPageByDocument: pdfAdapter.selectors.getCurrentPageByDocument,
    getViewerState: pdfAdapter.selectors.getViewerState,
    viewerIdentity,
  });

  return (
    <PdfCurrentProvider value={currentPdfFacade}>
      {children}
    </PdfCurrentProvider>
  );
}
