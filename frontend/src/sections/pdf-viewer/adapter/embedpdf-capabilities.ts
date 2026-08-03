import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";
import type { PdfTask } from "@embedpdf/models";
import type { PdfAnnotationObject } from "@embedpdf/models";
import type { AnnotationTransferItem } from "@embedpdf/plugin-annotation";

import type { PdfViewportRect } from "@/sections/pdf-viewer/pdf-viewer-geometry-types";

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
  createAnnotation: (pageIndex: number, annotation: unknown) => void;
  deleteAnnotation?: (pageIndex: number, annotationId: string) => void;
  getAnnotations?: () => Array<{
    commitState: "new" | "dirty" | "moved" | "deleted" | "synced" | "ignored";
    object: PdfAnnotationObject;
  }>;
  exportAnnotations?: () =>
    TaskLike<AnnotationTransferItem[]> | Promise<AnnotationTransferItem[]>;
  importAnnotations?: (items: AnnotationTransferItem[]) => void;
  purgeAnnotation?: (pageIndex: number, annotationId: string) => void;
  updateAnnotation?: (
    pageIndex: number,
    annotationId: string,
    patch: Partial<PdfAnnotationObject>,
  ) => void;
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
  ) => void;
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

export interface AnnotationAutosaveCapabilities {
  annotation: AnnotationCapability;
}

export interface ViewerCapabilities {
  documentManager: DocumentManagerCapability;
  selection: EmbedPdfSelectionCapability | null;
  annotation: AnnotationCapability | null;
  scroll: ScrollCapability | null;
  viewport: ViewportCapability | null;
  exportApi: ExportCapability | null;
  annotationAutosave: AnnotationAutosaveCapabilities | null;
}

export type ViewerCapabilitiesResult =
  | {
      ok: true;
      capabilities: ViewerCapabilities;
    }
  | {
      ok: false;
      reason: "missing-document-manager";
    };

function readPluginCapability<T>(
  registry: PluginRegistry,
  name: string,
): T | null {
  const capability = registry.getPlugin(name)?.provides?.();
  return capability === null || capability === undefined
    ? null
    : (capability as T);
}

export function readViewerCapabilities(
  registry: PluginRegistry,
): ViewerCapabilitiesResult {
  const documentManager = readPluginCapability<DocumentManagerCapability>(
    registry,
    "document-manager",
  );
  if (!documentManager) {
    return { ok: false, reason: "missing-document-manager" };
  }

  const annotation = readPluginCapability<AnnotationCapability>(
    registry,
    "annotation",
  );
  const exportApi = readPluginCapability<ExportCapability>(registry, "export");

  return {
    ok: true,
    capabilities: {
      documentManager,
      selection: readPluginCapability<EmbedPdfSelectionCapability>(
        registry,
        "selection",
      ),
      annotation,
      scroll: readPluginCapability<ScrollCapability>(registry, "scroll"),
      viewport: readPluginCapability<ViewportCapability>(registry, "viewport"),
      exportApi,
      annotationAutosave: annotation ? { annotation } : null,
    },
  };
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
  getSelectedText: () => PdfTask<string[]>;
  clear: () => void;
  onSelectionChange: (
    listener: (selection: unknown | null) => void,
  ) => () => void;
  onEndSelection: (listener: (event: { modeId: string }) => void) => () => void;
}

export interface EmbedPdfSelectionCapability {
  forDocument: (documentId: string) => EmbedPdfSelectionScope;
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
  getMetrics: () => { visiblePages: number[] };
  getRectPositionForPage: (
    pageIndex: number,
    rect: PdfViewportRect,
  ) => PdfViewportRect | null;
}
