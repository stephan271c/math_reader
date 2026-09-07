"use client";

import { useMemo, type ReactNode } from "react";

import { usePdfAdapterGeometry } from "./adapter/pdf-viewer-adapter-context";
import { usePdfViewerDocument } from "./pdf-viewer-document-context";
import { usePdfViewerIdentityRuntime } from "./pdf-viewer-identity-context";
import {
  PdfViewerGeometryContext,
  type PdfViewerGeometryContextValue,
} from "./pdf-viewer-geometry-context";

export function PdfViewerGeometryRuntime({
  children,
}: {
  children: ReactNode;
}) {
  const pdfAdapter = usePdfAdapterGeometry();
  const documentFacade = usePdfViewerDocument();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const geometryFacade = useMemo<PdfViewerGeometryContextValue>(
    () => ({
      ...pdfAdapter.geometry,
      activeViewerDocumentId: documentFacade.viewerState.activeDocumentId,
      backendDocumentIdForViewerId: viewerIdentity.backendDocumentIdForViewerId,
    }),
    [
      documentFacade.viewerState.activeDocumentId,
      pdfAdapter.geometry,
      viewerIdentity,
    ],
  );

  return (
    <PdfViewerGeometryContext.Provider value={geometryFacade}>
      {children}
    </PdfViewerGeometryContext.Provider>
  );
}
