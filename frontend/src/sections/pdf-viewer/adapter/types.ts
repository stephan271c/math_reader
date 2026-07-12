import type { DocumentRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type {
  OpenDocumentOptions,
  ScrollPageTargetOptions,
} from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import type {
  PdfViewerLayoutElementOptions,
  PdfViewerLayoutElements,
  PdfViewportRect,
} from "@/sections/pdf-viewer/pdf-viewer-geometry-types";
import type { PdfViewerRuntimeSnapshot } from "./pdf-viewer-runtime-store";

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

export interface AnnotationAutosaveHandle {
  commitAnnotations: (viewerDocumentId: string) => Promise<void>;
  exportAnnotatedPdf: (viewerDocumentId: string) => Promise<ArrayBuffer>;
}

export interface AnnotationAutosaveAdapterPort {
  getAutosaveHandle: () => AnnotationAutosaveHandle | null;
}

// true means an available viewer capability accepted the synchronous
// create/purge command; false means the viewer could not perform it now.
export type TransientHighlightMutationAccepted = boolean;

export interface TransientAnnotationAdapterPort {
  createAnnotation: (
    viewerDocumentId: string,
    pageIndex: number,
    annotation: unknown,
  ) => TransientHighlightMutationAccepted;
  purgeAnnotation: (
    viewerDocumentId: string,
    pageIndex: number,
    annotationId: string,
  ) => TransientHighlightMutationAccepted;
}

export interface CitationHighlightAdapterPort {
  activateViewerDocument: (viewerDocumentId: string) => boolean;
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
  tempId: string;
}

export interface PdfAdapterState {
  readonly isReady: boolean;
  readonly openDocuments: ViewerState["documents"];
  readonly activeViewerDocumentId: string | null;
  readonly openViewerDocumentIds: ViewerState["openDocumentIds"];
  readonly pageByViewerDocumentId: Readonly<Record<string, number>>;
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

export interface PdfAdapterSelectors {
  getCurrentPageByDocument: () => Readonly<Record<string, number>>;
  getViewerDocuments: () => ViewerState["documents"];
  getViewerSnapshot: () => PdfViewerRuntimeSnapshot;
  getViewerState: () => ViewerState;
}

export interface PdfAdapterGeometry {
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
}

export interface PdfAdapterDocumentSlice {
  actions: PdfAdapterActions;
  state: PdfAdapterState;
}

export interface PdfAdapterGeometrySlice {
  geometry: PdfAdapterGeometry;
}

export type PdfAdapterCurrentSlice = Pick<
  PdfAdapterSelectors,
  "getCurrentPageByDocument" | "getViewerSnapshot" | "getViewerState"
>;

export type PdfAdapterIdentitySlice = Pick<
  PdfAdapterSelectors,
  "getViewerState"
>;

export interface PdfAdapterAnnotationSlice {
  annotationAutosavePort: AnnotationAutosaveAdapterPort;
}

export interface PdfAdapterHighlightSlice {
  citationHighlightPort: CitationHighlightAdapterPort;
  openBackendDocument: PdfAdapterActions["openBackendDocument"];
  transientAnnotationPort: TransientAnnotationAdapterPort;
}

export type PdfAdapterSelectionSlice = Pick<
  PdfAdapterSelectors,
  "getViewerState"
>;

export interface PdfAdapterUploadSlice {
  getViewerState: PdfAdapterSelectors["getViewerState"];
  openLocalBuffer: PdfAdapterActions["openLocalBuffer"];
}
