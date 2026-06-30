import type { DocumentRead } from "@/lib/backend-api";
import type { CurrentPdfPageContext } from "@/lib/chat-scope";
import type {
  DrawableHighlightRegion,
  HighlightRect,
} from "@/lib/pdf-highlights";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type {
  PdfViewerLayoutElementOptions,
  PdfViewerLayoutElements,
  PdfViewportRect,
} from "@/sections/pdf-viewer/pdf-viewer-geometry-types";
import type { LocalUploadListStateByTempId } from "@/sections/pdf-viewer/upload/local-upload-types";

export type ClearDocumentHighlightsTarget =
  | { type: "all" }
  | { type: "backend"; backendDocumentId: string }
  | { type: "viewer"; viewerDocumentId: string };

export interface PdfViewerCurrentContextSnapshot {
  currentPdfName: string | null;
  currentPdfDocumentId: string | null;
  currentPdfPage: CurrentPdfPageContext | null;
}

export interface OpenDocumentOptions {
  autoActivate?: boolean;
  initialPageNumber?: number;
}

export interface ScrollPageTargetOptions {
  pageCoordinates?: {
    x: number;
    y: number;
  };
  alignX?: number;
  alignY?: number;
}

export interface PdfViewerStateContextValue {
  viewerState: ViewerState;
  currentPageByDocument: Record<string, number>;
  isReady: boolean;
  localUploadListStateByTempId: LocalUploadListStateByTempId;
}

export interface PdfViewerActionsContextValue {
  openDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  openLocalDocument: (file: File) => Promise<void>;
  retryUpload: (viewerDocumentId: string) => void;
  activateDocument: (documentId: string) => void;
  closeDocument: (documentId: string) => Promise<void>;
  isDocumentOpen: (documentId: string) => boolean;
  backendDocumentIdForViewerId: (viewerDocumentId: string) => string | null;
  setDocumentCurrentPage: (documentId: string, pageNumber: number) => void;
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
  highlightBackendDocumentRegions: (
    backendDocumentId: string,
    regions: DrawableHighlightRegion[],
    options?: { pageIndices?: number[] },
  ) => Promise<void>;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  getCurrentPdfContext: () => PdfViewerCurrentContextSnapshot;
}

export type PdfViewerContextType = PdfViewerStateContextValue &
  PdfViewerActionsContextValue;

export interface ViewerHighlightAnnotationRef {
  id: string;
  pageIndex: number;
  rect: HighlightRect;
  segmentRects: HighlightRect[];
  contents: string;
}

export type {
  PdfViewerLayoutElementOptions,
  PdfViewerLayoutElements,
  PdfViewportRect,
};
