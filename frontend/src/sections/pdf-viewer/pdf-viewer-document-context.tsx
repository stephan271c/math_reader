"use client";

import { createContext, use } from "react";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import type { PdfViewerRuntimeSnapshot } from "./adapter/pdf-viewer-runtime-store";
import type { OpenDocumentOptions } from "./pdf-viewer-facade-types";
import type { ViewerDocumentIdentityResolver } from "./pdf-viewer-document-identity";

export type PdfViewerPublicIdentity = Pick<
  ViewerDocumentIdentityResolver,
  "backendDocumentIdForViewerId" | "openViewerDocumentIdForBackendId"
>;

export interface PdfViewerDocumentContextValue {
  viewerState: ViewerState;
  currentPageByDocument: Readonly<Record<string, number>>;
  getViewerSnapshot: () => PdfViewerRuntimeSnapshot;
  openDocument: (
    document: ProjectDocumentSummaryRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  openDocumentForHydration: (
    document: ProjectDocumentSummaryRead,
    options?: OpenDocumentOptions,
    signal?: AbortSignal,
  ) => Promise<void>;
  activateDocument: (documentId: string) => void;
  closeDocument: (documentId: string) => Promise<void>;
  isDocumentOpen: (documentId: string) => boolean;
  viewerIdentity: PdfViewerPublicIdentity;
}

export const PdfViewerDocumentContext = createContext<
  PdfViewerDocumentContextValue | undefined
>(undefined);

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
