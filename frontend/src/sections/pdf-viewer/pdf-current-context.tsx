"use client";

import { createContext, use, type ReactNode } from "react";

import type { PdfViewerCurrentContextSnapshot } from "./pdf-viewer-facade-types";

export interface PdfCurrentContextValue {
  getCurrentPdfContext: () => PdfViewerCurrentContextSnapshot;
}

export const PdfCurrentContext = createContext<
  PdfCurrentContextValue | undefined
>(undefined);

export function PdfCurrentProvider({
  children,
  value,
}: {
  children: ReactNode;
  value: PdfCurrentContextValue;
}) {
  return (
    <PdfCurrentContext.Provider value={value}>
      {children}
    </PdfCurrentContext.Provider>
  );
}

export function useCurrentPdfContext() {
  const context = use(PdfCurrentContext);
  if (!context) {
    throw new Error(
      "useCurrentPdfContext must be used within a PdfViewerProvider",
    );
  }
  return context;
}
