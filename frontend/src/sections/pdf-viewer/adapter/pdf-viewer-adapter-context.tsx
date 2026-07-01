"use client";

import { createContext, use, type ReactNode } from "react";

import { useEmbedPdfAdapter } from "./use-embedpdf-adapter";

export type PdfViewerAdapterRuntimeValue = ReturnType<typeof useEmbedPdfAdapter>;

const PdfViewerAdapterContext = createContext<
  PdfViewerAdapterRuntimeValue | undefined
>(undefined);

export function PdfViewerAdapterProvider({
  children,
  value,
}: {
  children: ReactNode;
  value: PdfViewerAdapterRuntimeValue;
}) {
  return (
    <PdfViewerAdapterContext.Provider value={value}>
      {children}
    </PdfViewerAdapterContext.Provider>
  );
}

export function usePdfViewerAdapter() {
  const context = use(PdfViewerAdapterContext);
  if (!context) {
    throw new Error(
      "usePdfViewerAdapter must be used within a PdfViewerAdapterRuntime",
    );
  }
  return context;
}
