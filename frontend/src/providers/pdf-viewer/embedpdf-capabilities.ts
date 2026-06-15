import type { ViewerDocumentSnapshot } from "@/lib/pdf-viewer-state";
import type { PdfViewportRect } from "./types";

export interface TaskLike<T> {
  toPromise?: () => Promise<T>;
  wait?: (
    resolve: (value: T) => void,
    reject?: (error: unknown) => void,
  ) => void;
}

export function taskToPromise<T>(
  task: TaskLike<T> | Promise<T> | T,
): Promise<T> {
  if (task && typeof task === "object" && "toPromise" in task) {
    const taskLike = task as TaskLike<T>;
    if (taskLike.toPromise) return taskLike.toPromise();
  }
  if (task && typeof task === "object" && "wait" in task) {
    const taskLike = task as TaskLike<T>;
    const wait = taskLike.wait;
    if (wait) {
      return new Promise<T>((resolve, reject) => wait(resolve, reject));
    }
  }
  return Promise.resolve(task as T);
}

export interface PluginRegistry {
  getPlugin: (name: string) => { provides?: () => unknown } | null | undefined;
}

export interface EmbedPdfDocumentState {
  id: string;
  name?: string;
  status: "loading" | "loaded" | "error";
  error: string | null;
}

export interface EmbedPdfDocumentErrorEvent {
  documentId: string;
  message: string;
}

export interface DocumentManagerCapability {
  closeDocument: (documentId: string) => TaskLike<void>;
  getActiveDocumentId: () => string | null;
  getDocumentOrder: () => string[];
  getOpenDocuments: () => EmbedPdfDocumentState[];
  isDocumentOpen: (documentId: string) => boolean;
  onActiveDocumentChanged: (listener: () => void) => () => void;
  onDocumentClosed: (listener: (documentId: string) => void) => () => void;
  onDocumentError: (
    listener: (event: EmbedPdfDocumentErrorEvent) => void,
  ) => () => void;
  onDocumentOpened: (
    listener: (document: EmbedPdfDocumentState) => void,
  ) => () => void;
  onDocumentOrderChanged: (listener: () => void) => () => void;
  openDocumentBuffer: (options: {
    buffer: ArrayBuffer;
    name: string;
    documentId?: string;
    autoActivate?: boolean;
  }) => TaskLike<unknown>;
  setActiveDocument: (documentId: string) => void;
}

export interface AnnotationDocumentScope {
  commit?: () => TaskLike<unknown>;
  createAnnotation: (pageIndex: number, annotation: unknown) => unknown;
  deleteAnnotation?: (pageIndex: number, annotationId: string) => unknown;
  purgeAnnotation?: (pageIndex: number, annotationId: string) => unknown;
}

export interface AnnotationCapability {
  forDocument: (documentId: string) => AnnotationDocumentScope;
  onAnnotationEvent?: (
    listener: (event: AnnotationEvent) => void,
  ) => () => void;
  purgeAnnotation?: (
    pageIndex: number,
    annotationId: string,
    documentId?: string,
  ) => unknown;
  setActiveTool?: (tool: string | null) => void;
}

export interface AnnotationEvent {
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

export interface ExportDocumentScope {
  saveAsCopy: () => TaskLike<ArrayBuffer>;
}

export interface ExportCapability extends ExportDocumentScope {
  forDocument?: (documentId: string) => ExportDocumentScope;
}

export const ANNOTATION_AUTOSAVE_CAPABILITY_ERROR =
  "Annotation autosave requested before viewer capabilities were registered.";

export function requireAnnotationAutosaveCapabilities(
  exportApi: ExportCapability | null,
  annotation: AnnotationCapability | null,
): { exportApi: ExportCapability; annotation: AnnotationCapability } {
  if (!exportApi || !annotation) {
    throw new Error(ANNOTATION_AUTOSAVE_CAPABILITY_ERROR);
  }
  return { exportApi, annotation };
}

export function resolveAnnotationAutosaveCapabilities(options: {
  exportApi: ExportCapability | null;
  annotation: AnnotationCapability | null;
  uploadStatus: ViewerDocumentSnapshot["uploadStatus"];
}): { exportApi: ExportCapability; annotation: AnnotationCapability } | null {
  if (
    options.uploadStatus === "uploading" ||
    options.uploadStatus === "error"
  ) {
    return null;
  }
  return requireAnnotationAutosaveCapabilities(
    options.exportApi,
    options.annotation,
  );
}

export interface EmbedPdfRect {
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

export interface EmbedPdfFormattedSelection {
  pageIndex: number;
  rect: EmbedPdfRect;
  segmentRects: EmbedPdfRect[];
}

export interface EmbedPdfSelectionScope {
  getFormattedSelection: () => EmbedPdfFormattedSelection[];
  getSelectedText: () => {
    toPromise: () => Promise<string[]>;
  };
}

export interface EmbedPdfSelectionCapability {
  forDocument: (documentId: string) => EmbedPdfSelectionScope;
  onSelectionChange: (
    listener: (event: {
      documentId: string;
      selection: unknown | null;
      modeId: string;
    }) => void,
  ) => () => void;
}

export interface EmbedPdfPageWithSize {
  index: number;
  size: {
    width: number;
    height: number;
  };
}

export interface ScopedScrollCapability {
  getSpreadPagesWithRotatedSize?: () => EmbedPdfPageWithSize[][];
  getRectPositionForPage: (
    pageIndex: number,
    rect: PdfViewportRect,
  ) => PdfViewportRect | null;
}

export function toViewerDocument(
  document: EmbedPdfDocumentState,
): ViewerDocumentSnapshot {
  return {
    id: document.id,
    name: document.name,
    status: document.status,
    error: document.error,
  };
}
