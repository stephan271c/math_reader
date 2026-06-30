import type { ScrollToPageOptions } from "@embedpdf/plugin-scroll";

import type { DocumentRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";

export interface PdfAnnotationEvent {
  type?: string;
  documentId?: string;
  pageIndex?: number;
  annotation?: {
    id?: string;
    object?: {
      id?: string;
      custom?: { transient?: boolean; source?: string };
    };
    custom?: { transient?: boolean; source?: string };
  };
}

export interface PdfSelectionRect {
  origin?: {
    x: number;
    y: number;
  };
  size?: {
    width: number;
    height: number;
  };
  x?: number;
  y?: number;
  width?: number;
  height?: number;
}

export interface PdfFormattedSelection {
  pageIndex: number;
  rect?: PdfSelectionRect;
  segmentRects?: PdfSelectionRect[];
}

export interface PdfSelectionReader {
  getFormattedSelection: () => PdfFormattedSelection[];
  getSelectedText: () => Promise<string[]>;
}

export interface PdfSelectionChange {
  documentId: string;
  hasSelection: boolean;
  reader: PdfSelectionReader | null;
}

export interface OpenDocumentOptions {
  autoActivate?: boolean;
  initialPageNumber?: number;
}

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

export type ScrollPageTargetOptions = Pick<
  ScrollToPageOptions,
  "alignX" | "alignY" | "pageCoordinates"
>;

export interface AnnotationAutosaveHandle {
  commitAnnotations: (viewerDocumentId: string) => Promise<void>;
  exportAnnotatedPdf: (viewerDocumentId: string) => Promise<ArrayBuffer>;
}

export interface AnnotationAutosaveAdapterPort {
  getAutosaveHandle: () => AnnotationAutosaveHandle | null;
}

export interface TransientAnnotationAdapterPort {
  createAnnotation: (
    viewerDocumentId: string,
    pageIndex: number,
    annotation: unknown,
  ) => void;
  purgeAnnotation: (
    viewerDocumentId: string,
    pageIndex: number,
    annotationId: string,
  ) => void;
}

export interface CitationHighlightAdapterPort {
  activateViewerDocument: (viewerDocumentId: string) => boolean;
  createAnnotation: (
    viewerDocumentId: string,
    pageIndex: number,
    annotation: unknown,
  ) => boolean;
  isViewerDocumentAvailable: (viewerDocumentId: string) => boolean;
  scrollToPage: (
    viewerDocumentId: string,
    pageIndex: number,
    options?: ScrollPageTargetOptions,
  ) => void;
}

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
  ) => Promise<void>;
  openDocument: (
    document: DocumentRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  openLocalBuffer: (input: LocalBufferOpenInput) => Promise<string>;
}
