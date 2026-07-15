"use client";

import { createContext, use } from "react";

import type { PdfAdapterGeometry } from "./adapter/types";

export interface PdfViewerGeometryContextValue extends PdfAdapterGeometry {
  activeViewerDocumentId: string | null;
  backendDocumentIdForViewerId: (viewerDocumentId: string) => string | null;
}

export const PdfViewerGeometryContext = createContext<
  PdfViewerGeometryContextValue | undefined
>(undefined);

export function usePdfViewerGeometry() {
  const context = use(PdfViewerGeometryContext);
  if (!context) {
    throw new Error(
      "usePdfViewerGeometry must be used within a PdfViewerProvider",
    );
  }
  return context;
}
