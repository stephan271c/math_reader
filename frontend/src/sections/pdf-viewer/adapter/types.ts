import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import type { ViewerState } from "@/lib/pdf/viewer-state";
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
import type { AnnotationSnapshot } from "../annotations/annotation-snapshot";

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

export type PdfSelectionEvent =
  | Readonly<{
      type: "change";
      documentId: string;
      hasSelection: boolean;
      revision: number;
    }>
  | Readonly<{
      type: "end";
      documentId: string;
      formattedSelection: PdfFormattedSelection[];
      revision: number;
      selectedText: Promise<string[]>;
    }>;

export interface PdfSelectionAdapterPort {
  clearNativeSelection: (viewerDocumentId: string) => boolean;
}

export interface AnnotationAutosaveHandle {
  applySnapshot: (
    viewerDocumentId: string,
    snapshot: AnnotationSnapshot,
  ) => Promise<void>;
  captureSourceAnnotations: (viewerDocumentId: string) => Promise<void>;
  resetDocument: (viewerDocumentId: string) => void;
  serializeSnapshot: (viewerDocumentId: string) => Promise<AnnotationSnapshot>;
}

export interface AnnotationAutosaveAdapterPort {
  getAutosaveHandle: () => AnnotationAutosaveHandle | null;
  registerFlushHandler: (
    handler: (viewerDocumentId: string) => Promise<void>,
  ) => () => void;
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

export interface PdfAdapterActions {
  activateDocument: (viewerDocumentId: string) => void;
  closeDocument: (viewerDocumentId: string) => Promise<void>;
  isDocumentOpen: (viewerDocumentId: string) => boolean;
  openBackendDocument: (
    document: ProjectDocumentSummaryRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  openBackendDocumentForHydration: (
    document: ProjectDocumentSummaryRead,
    options?: OpenDocumentOptions,
    signal?: AbortSignal,
  ) => Promise<void>;
  openDocument: (
    document: ProjectDocumentSummaryRead,
    options?: OpenDocumentOptions,
  ) => Promise<void>;
  openLocalBuffer: (input: LocalBufferOpenInput) => Promise<string>;
}

export interface PdfAdapterSelectors {
  getCurrentPageByDocument: () => Readonly<Record<string, number>>;
  getViewerSnapshot: () => PdfViewerRuntimeSnapshot;
  getViewerState: () => ViewerState;
}

export interface PdfAdapterGeometry {
  getVisiblePageNumbers: (documentId: string) => readonly number[];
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
  snapshot: PdfViewerRuntimeSnapshot;
}

export interface PdfAdapterGeometrySlice {
  geometry: PdfAdapterGeometry;
}

export type PdfAdapterCurrentSlice = Pick<
  PdfAdapterSelectors,
  "getCurrentPageByDocument" | "getViewerSnapshot" | "getViewerState"
>;

export interface PdfAdapterAnnotationSlice {
  annotationAutosavePort: AnnotationAutosaveAdapterPort;
}

export interface PdfAdapterSelectionSlice {
  selectionPort: PdfSelectionAdapterPort;
}

export interface PdfAdapterHighlightSlice {
  annotationCapabilityRevision: number;
  citationHighlightPort: CitationHighlightAdapterPort;
  openBackendDocument: PdfAdapterActions["openBackendDocument"];
  transientAnnotationPort: TransientAnnotationAdapterPort;
}

export interface PdfAdapterUploadSlice {
  getViewerState: PdfAdapterSelectors["getViewerState"];
  openLocalBuffer: PdfAdapterActions["openLocalBuffer"];
  viewerState: ViewerState;
}
