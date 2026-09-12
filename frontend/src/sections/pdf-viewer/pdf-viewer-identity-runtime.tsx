"use client";

import { useMemo, type ReactNode } from "react";
import { useWorkspaceArtifact } from "@/sections/workspace/workspace-artifact-context";

import {
  usePdfAdapterCurrent,
  usePdfAdapterDocument,
} from "./adapter/pdf-viewer-adapter-context";
import {
  PdfViewerDocumentContext,
  type PdfViewerDocumentContextValue,
} from "./pdf-viewer-document-context";
import { useViewerDocumentIdentityController } from "./pdf-viewer-document-identity";
import { PdfViewerIdentityContext } from "./pdf-viewer-identity-context";
import { usePdfViewerUploadRuntime } from "./upload/pdf-viewer-upload-runtime";

export function PdfViewerIdentityRuntime({
  children,
}: {
  children: ReactNode;
}) {
  const { showPdf } = useWorkspaceArtifact();
  const pdfAdapter = usePdfAdapterDocument();
  const { activateDocument, openDocument } = pdfAdapter.actions;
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
      activateDocument: (documentId) => {
        showPdf();
        activateDocument(documentId);
      },
      closeDocument: pdfAdapter.actions.closeDocument,
      currentPageByDocument: pdfAdapter.snapshot.currentPageByDocument,
      getViewerSnapshot: pdfAdapterCurrent.getViewerSnapshot,
      isDocumentOpen: pdfAdapter.actions.isDocumentOpen,
      openDocument: (...args) => {
        showPdf();
        return openDocument(...args);
      },
      openDocumentForHydration:
        pdfAdapter.actions.openBackendDocumentForHydration,
      viewerIdentity: publicViewerIdentity,
      viewerState: pdfAdapter.snapshot.viewerState,
    }),
    [
      activateDocument,
      openDocument,
      pdfAdapter.actions.closeDocument,
      pdfAdapter.actions.isDocumentOpen,
      pdfAdapter.actions.openBackendDocumentForHydration,
      pdfAdapter.snapshot.currentPageByDocument,
      pdfAdapter.snapshot.viewerState,
      pdfAdapterCurrent.getViewerSnapshot,
      publicViewerIdentity,
      showPdf,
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
