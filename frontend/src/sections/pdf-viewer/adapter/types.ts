import type { RefObject } from "react";

import type { DocumentRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type { OpenDocumentOptions } from "@/providers/pdf-viewer/types";

export interface LocalBufferOpenInput {
  file: File;
  fileName: string;
  openDocumentIds: string[];
  tempId: string;
}

export interface PdfAdapterState {
  isReady: boolean;
  openDocuments: ViewerState["documents"];
  activeViewerDocumentId: string | null;
  openViewerDocumentIds: string[];
  pageByViewerDocumentId: Record<string, number>;
}

export interface PdfAdapterActions {
  activateDocument: (viewerDocumentId: string) => void;
  closeDocument: (viewerDocumentId: string) => Promise<void>;
  isDocumentOpen: (viewerDocumentId: string) => boolean;
  openBackendDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<string | null>;
  openDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  openLocalBuffer: (input: LocalBufferOpenInput) => Promise<string>;
}

export interface PdfAdapterStateRefs {
  currentPageByDocumentRef: RefObject<Record<string, number>>;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
  viewerStateRef: RefObject<ViewerState>;
}
