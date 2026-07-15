"use client";

import { createContext, use } from "react";

import type { PdfViewerCurrentContextSnapshot } from "./pdf-viewer-facade-types";

export interface PdfCurrentContextValue {
  getCurrentPdfContext: () => PdfViewerCurrentContextSnapshot;
}

export const PdfCurrentContext = createContext<
  PdfCurrentContextValue | undefined
>(undefined);

export function useCurrentPdfContext() {
  const context = use(PdfCurrentContext);
  if (!context) {
    throw new Error(
      "useCurrentPdfContext must be used within a PdfViewerProvider",
    );
  }
  return context;
}
