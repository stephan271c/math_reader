"use client";

import { createContext, use, type ReactNode } from "react";

import type { PdfAdapterGeometry } from "./adapter/types";

export interface PdfViewerGeometryContextValue extends PdfAdapterGeometry {
  activeViewerDocumentId: string | null;
  backendDocumentIdForViewerId: (viewerDocumentId: string) => string | null;
}

export const PdfViewerGeometryContext = createContext<
  PdfViewerGeometryContextValue | undefined
>(undefined);

export function PdfViewerGeometryProvider({
  children,
  value,
}: {
  children: ReactNode;
  value: PdfViewerGeometryContextValue;
}) {
  return (
    <PdfViewerGeometryContext.Provider value={value}>
      {children}
    </PdfViewerGeometryContext.Provider>
  );
}

export function usePdfViewerGeometry() {
  const context = use(PdfViewerGeometryContext);
  if (!context) {
    throw new Error(
      "usePdfViewerGeometry must be used within a PdfViewerProvider",
    );
  }
  return context;
}
