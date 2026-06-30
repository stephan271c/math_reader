"use client";

import { createContext, use, type ReactNode } from "react";

import type { DocumentRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type { OpenDocumentOptions } from "./pdf-viewer-facade-types";

export interface PdfViewerDocumentContextValue {
  viewerState: ViewerState;
  currentPageByDocument: Record<string, number>;
  isReady: boolean;
  openDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  activateDocument: (documentId: string) => void;
  closeDocument: (documentId: string) => Promise<void>;
  isDocumentOpen: (documentId: string) => boolean;
  setDocumentCurrentPage: (documentId: string, pageNumber: number) => void;
}

export const PdfViewerDocumentContext = createContext<
  PdfViewerDocumentContextValue | undefined
>(undefined);

export function PdfViewerDocumentProvider({
  children,
  value,
}: {
  children: ReactNode;
  value: PdfViewerDocumentContextValue;
}) {
  return (
    <PdfViewerDocumentContext.Provider value={value}>
      {children}
    </PdfViewerDocumentContext.Provider>
  );
}

export function usePdfViewerDocument() {
  const context = use(PdfViewerDocumentContext);
  if (!context) {
    throw new Error(
      "usePdfViewerDocument must be used within a PdfViewerProvider",
    );
  }
  return context;
}
