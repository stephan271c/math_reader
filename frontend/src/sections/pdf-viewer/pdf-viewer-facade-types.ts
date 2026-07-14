import type { CurrentPdfPageContext } from "@/lib/chat/scope";
import type { HighlightRect } from "@/lib/pdf/highlights";
import type {
  PdfViewerLayoutElementOptions,
  PdfViewerLayoutElements,
  PdfViewportRect,
} from "@/sections/pdf-viewer/pdf-viewer-geometry-types";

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
