"use client";

import { createContext, use, type ReactNode } from "react";

import type {
  PdfViewerLayoutElementOptions,
  PdfViewerLayoutElements,
  PdfViewportRect,
} from "./pdf-viewer-geometry-types";

export interface PdfViewerGeometryContextValue {
  activeViewerDocumentId: string | null;
  backendDocumentIdForViewerId: (viewerDocumentId: string) => string | null;
  getPageRectContentPosition: (
    documentId: string,
    pageIndex: number,
    rect: PdfViewportRect,
  ) => PdfViewportRect | null;
  getPageContentBounds: (
    documentId: string,
    pageIndex: number,
  ) => PdfViewportRect | null;
  getViewerLayoutElements: (
    options?: PdfViewerLayoutElementOptions,
  ) => PdfViewerLayoutElements | null;
  getViewerLayoutMutationTarget: () => Node | null;
  subscribeToPdfViewportChanges: (
    documentId: string,
    listener: () => void,
  ) => () => void;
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
