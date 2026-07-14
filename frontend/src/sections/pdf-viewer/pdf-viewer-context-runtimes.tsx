"use client";

import { useCallback, useMemo, type ReactNode } from "react";

import { activeViewerDocumentSnapshot } from "@/lib/pdf/viewer-state";
import {
  usePdfAdapterCurrent,
  usePdfAdapterGeometry,
} from "./adapter/pdf-viewer-adapter-context";
import {
  PdfCurrentProvider,
  type PdfCurrentContextValue,
} from "./pdf-current-context";
import { usePdfViewerDocumentFacadeRuntime } from "./pdf-viewer-document-runtime";
import { usePdfViewerIdentityRuntime } from "./pdf-viewer-identity-runtime";
import {
  PdfViewerGeometryProvider,
  type PdfViewerGeometryContextValue,
} from "./pdf-viewer-geometry-context";

export function PdfViewerGeometryRuntime({
  children,
}: {
  children: ReactNode;
}) {
  const pdfAdapter = usePdfAdapterGeometry();
  const documentFacade = usePdfViewerDocumentFacadeRuntime();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const geometryFacade = useMemo<PdfViewerGeometryContextValue>(
    () => ({
      ...pdfAdapter.geometry,
      activeViewerDocumentId: documentFacade.viewerState.activeDocumentId,
      backendDocumentIdForViewerId:
        viewerIdentity.backendDocumentIdForViewerId,
    }),
    [
      documentFacade.viewerState.activeDocumentId,
      pdfAdapter.geometry,
      viewerIdentity,
    ],
  );

  return (
    <PdfViewerGeometryProvider value={geometryFacade}>
      {children}
    </PdfViewerGeometryProvider>
  );
}

export function PdfCurrentRuntime({ children }: { children: ReactNode }) {
  const { getCurrentPageByDocument, getViewerState } = usePdfAdapterCurrent();
  const viewerIdentity = usePdfViewerIdentityRuntime();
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
  }, [getCurrentPageByDocument, getViewerState, viewerIdentity]);
  const currentPdfFacade = useMemo<PdfCurrentContextValue>(
    () => ({ getCurrentPdfContext }),
    [getCurrentPdfContext],
  );

  return (
    <PdfCurrentProvider value={currentPdfFacade}>
      {children}
    </PdfCurrentProvider>
  );
}
