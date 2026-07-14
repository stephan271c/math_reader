"use client";

import { createContext, use, type ReactNode } from "react";

import type { DocumentRead } from "@/lib/api/backend";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import type { PdfViewerRuntimeSnapshot } from "./adapter/pdf-viewer-runtime-store";
import type { OpenDocumentOptions } from "./pdf-viewer-facade-types";
import type { ViewerDocumentIdentityResolver } from "./pdf-viewer-document-identity";

export type PdfViewerPublicIdentity = Pick<
  ViewerDocumentIdentityResolver,
  "backendDocumentIdForViewerId" | "openViewerDocumentIdForBackendId"
>;

export interface PdfViewerDocumentFacadeValue {
  viewerState: ViewerState;
  currentPageByDocument: Readonly<Record<string, number>>;
  getViewerSnapshot: () => PdfViewerRuntimeSnapshot;
  isReady: boolean;
  openDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  openDocumentForHydration: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  activateDocument: (documentId: string) => void;
  closeDocument: (documentId: string) => Promise<void>;
  isDocumentOpen: (documentId: string) => boolean;
}

export interface PdfViewerDocumentContextValue extends PdfViewerDocumentFacadeValue {
  viewerIdentity: PdfViewerPublicIdentity;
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

export function useOptionalPdfViewerDocument() {
  return use(PdfViewerDocumentContext) ?? null;
}
