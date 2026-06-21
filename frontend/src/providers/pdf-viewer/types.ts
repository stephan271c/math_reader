import type { ScrollToPageOptions } from "@embedpdf/plugin-scroll";
import type { PDFViewerRef } from "@embedpdf/react-pdf-viewer";
import type { RefObject } from "react";

import type { DocumentChatAnchorRead, DocumentRead } from "@/lib/backend-api";
import type { HighlightRect, RegionGeometry } from "@/lib/pdf-highlights";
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

export interface PdfViewerContextType {
  viewerKey: string;
  viewerRef: RefObject<PDFViewerRef | null>;
  viewerState: ViewerState;
  currentPageByDocument: Record<string, number>;
  chatAnchorsByDocument: Record<string, DocumentChatAnchorRead[]>;
  isReady: boolean;
  onViewerReady: (registry: PluginRegistry) => void;
  refreshDocumentChatAnchors: (documentId: string) => Promise<void>;
  removeChatAnchorsForThread: (threadId: string) => void;
  openDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  openLocalDocument: (
    request: LocalDocumentUploadRequest,
  ) => Promise<string | null>;
  retryUpload: (viewerDocumentId: string) => void;
  activateDocument: (documentId: string) => void;
  closeDocument: (documentId: string) => Promise<void>;
  isDocumentOpen: (documentId: string) => boolean;
  resolveDocumentId: (viewerId: string) => string;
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
  highlightDocumentRegions: (
    documentId: string,
    regions: RegionGeometry[],
    options?: { pageIndices?: number[] },
  ) => Promise<void>;
  clearDocumentHighlights: (documentId?: string) => void;
}

export interface OpenDocumentOptions {
  autoActivate?: boolean;
}

export interface LocalDocumentUploadRequest {
  file: File;
  title: string;
}

export interface LocalDocumentUploadCacheEntry {
  file: File;
  title: string;
}

export interface ViewerHighlightAnnotationRef {
  id: string;
  pageIndex: number;
  rect: HighlightRect;
  segmentRects: HighlightRect[];
}

export type ScrollPageTargetOptions = Pick<
  ScrollToPageOptions,
  "alignX" | "alignY" | "pageCoordinates"
>;
