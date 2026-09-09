"use client";

import { createContext, use } from "react";

import type {
  LocalUploadListState,
  LocalUploadListStateByTempId,
} from "./upload/local-upload-types";

export type LocalDocumentUploadListState = LocalUploadListState;
export type LocalDocumentUploadListStateByViewerId =
  LocalUploadListStateByTempId;

export interface PdfViewerUploadContextValue {
  importLocalDocument: (file: File) => Promise<void>;
  retryUpload: (viewerDocumentId: string) => void;
  localUploadRowStateByViewerId: LocalDocumentUploadListStateByViewerId;
}

export const PdfViewerUploadContext = createContext<
  PdfViewerUploadContextValue | undefined
>(undefined);

export function usePdfViewerUpload() {
  const context = use(PdfViewerUploadContext);
  if (!context) {
    throw new Error(
      "usePdfViewerUpload must be used within a PdfViewerProvider",
    );
  }
  return context;
}
