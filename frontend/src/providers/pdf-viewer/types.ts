import type { ScrollToPageOptions } from "@embedpdf/plugin-scroll";
import type { PDFViewerRef } from "@embedpdf/react-pdf-viewer";
import type { RefObject } from "react";

import type { DocumentChatAnchorRead, DocumentRead } from "@/lib/backend-api";
import type { CurrentPdfPageContext } from "@/lib/chat-scope";
import type {
  DrawableHighlightRegion,
  HighlightRect,
} from "@/lib/pdf-highlights";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type { PluginRegistry } from "./embedpdf-capabilities";

export interface PdfViewportRect {
  origin: {
    x: number;
    y: number;
  };
  size: {
    width: number;
    height: number;
  };
}

export interface ChatAnchorRefreshOptions {
  isCurrent?: () => boolean;
}

export type ClearDocumentHighlightsTarget =
  | { type: "all" }
  | { type: "backend"; backendDocumentId: string }
  | { type: "viewer"; viewerDocumentId: string };

export interface PdfViewerCurrentContextSnapshot {
  currentPdfName: string | null;
  currentPdfDocumentId: string | null;
  currentPdfPage: CurrentPdfPageContext | null;
}

export interface PdfViewerStateContextValue {
  viewerKey: string;
  viewerRef: RefObject<PDFViewerRef | null>;
  viewerState: ViewerState;
  currentPageByDocument: Record<string, number>;
  chatAnchorsByDocument: Record<string, DocumentChatAnchorRead[]>;
  isReady: boolean;
}

export interface PdfViewerActionsContextValue {
  onViewerReady: (registry: PluginRegistry) => void;
  refreshBackendDocumentChatAnchors: (
    backendDocumentId: string,
    options?: ChatAnchorRefreshOptions,
  ) => Promise<void>;
  removeChatAnchorsForThread: (threadId: string) => void;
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

export interface OpenDocumentOptions {
  autoActivate?: boolean;
}

export interface ViewerHighlightAnnotationRef {
  id: string;
  pageIndex: number;
  rect: HighlightRect;
  segmentRects: HighlightRect[];
  contents: string;
}

export type ScrollPageTargetOptions = Pick<
  ScrollToPageOptions,
  "alignX" | "alignY" | "pageCoordinates"
>;
