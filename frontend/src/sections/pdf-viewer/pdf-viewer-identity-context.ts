"use client";

import { createContext, use } from "react";
import type { ViewerDocumentIdentityResolver } from "./pdf-viewer-document-identity";

export const PdfViewerIdentityContext = createContext<
  ViewerDocumentIdentityResolver | undefined
>(undefined);

export function usePdfViewerIdentityRuntime() {
  const context = use(PdfViewerIdentityContext);
  if (!context) {
    throw new Error(
      "usePdfViewerIdentityRuntime must be used within a PdfViewerIdentityRuntime",
    );
  }
  return context;
}
