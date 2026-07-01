"use client";

import { createContext, use, type ReactNode } from "react";

export interface LocalDocumentUploadListState {
  backendDocumentId?: string;
  canRetry: boolean;
  errorMessage?: string;
  status: "opening" | "uploading" | "error" | "synced";
}

export type LocalDocumentUploadListStateByViewerId = Record<
  string,
  LocalDocumentUploadListState
>;

export interface PdfViewerUploadContextValue {
  openLocalDocument: (file: File) => Promise<void>;
  retryUpload: (viewerDocumentId: string) => void;
  localUploadRowStateByViewerId: LocalDocumentUploadListStateByViewerId;
}

export const PdfViewerUploadContext = createContext<
  PdfViewerUploadContextValue | undefined
>(undefined);

export function PdfViewerUploadProvider({
  children,
  value,
}: {
  children: ReactNode;
  value: PdfViewerUploadContextValue;
}) {
  return (
    <PdfViewerUploadContext.Provider value={value}>
      {children}
    </PdfViewerUploadContext.Provider>
  );
}

export function usePdfViewerUpload() {
  const context = use(PdfViewerUploadContext);
  if (!context) {
    throw new Error(
      "usePdfViewerUpload must be used within a PdfViewerProvider",
    );
  }
  return context;
}
