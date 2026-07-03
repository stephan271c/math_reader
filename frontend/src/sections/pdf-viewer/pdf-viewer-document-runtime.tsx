"use client";

import { createContext, use, type ReactNode } from "react";

import type { PdfViewerDocumentFacadeValue } from "./pdf-viewer-document-context";
import { usePdfViewerDocumentController } from "./pdf-viewer-document-controller";
import { usePdfAdapterDocument } from "./adapter/pdf-viewer-adapter-context";

const PdfViewerDocumentFacadeContext = createContext<
  PdfViewerDocumentFacadeValue | undefined
>(undefined);

export function PdfViewerDocumentFacadeRuntime({
  children,
}: {
  children: ReactNode;
}) {
  const pdfAdapter = usePdfAdapterDocument();
  const documentFacade = usePdfViewerDocumentController({
    actions: pdfAdapter.actions,
    state: pdfAdapter.state,
  });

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
