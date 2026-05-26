"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
  type RefObject,
  type SetStateAction,
} from "react";
import { PdfAnnotationSubtype } from "@embedpdf/models";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";
import type { PDFViewerRef } from "@embedpdf/react-pdf-viewer";
import { toast } from "sonner";

import {
  getDocumentPdfBuffer,
  getProjectByName,
  listDocumentChatAnchors,
  resolveDocumentSelection,
  saveAnnotatedDocumentPdf,
  uploadProjectDocument,
  type DocumentChatAnchorRead,
  type DocumentRead,
} from "@/lib/backend-api";
import { isApiErrorCode } from "@/lib/api-errors";
import { removeChatAnchorsForThreadFromCache } from "@/lib/chat-anchor-cache";
import { useExtractionSettings } from "@/hooks/use-extraction-settings";
import { isDocumentRetryableFailure } from "@/lib/document-status";
import {
  buildPendingSelectionFromEmbedPdf,
  pendingSelectionFromResolutionFailure,
  pendingSelectionFromResolvedSelection,
} from "@/lib/embedpdf-selection";
import { normalizeRegions, type RegionGeometry } from "@/lib/pdf-highlights";
import {
  applyViewerActiveDocument,
  applyViewerClosedDocument,
  applyViewerDocumentOrder,
  createViewerState,
  hasOpenViewerDocument,
  matchingViewerDocumentIds,
  upsertViewerDocument,
  viewerDocumentIdMatches,
  type ViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { projectNameFromFileName } from "@/lib/projects";
import { useProject, useSelection } from "@/providers/Project";

const ANNOTATION_AUTOSAVE_DELAY_MS = 900;

interface TaskLike<T> {
  toPromise?: () => Promise<T>;
  wait?: (
    resolve: (value: T) => void,
    reject?: (error: unknown) => void,
  ) => void;
}

function taskToPromise<T>(task: TaskLike<T> | Promise<T> | T): Promise<T> {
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

interface PluginRegistry {
  getPlugin: (name: string) => { provides?: () => unknown } | null | undefined;
}

interface DocumentManagerCapability {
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

interface AnnotationDocumentScope {
  commit?: () => TaskLike<unknown>;
  createAnnotation: (pageIndex: number, annotation: unknown) => unknown;
  deleteAnnotation?: (pageIndex: number, annotationId: string) => unknown;
  purgeAnnotation?: (pageIndex: number, annotationId: string) => unknown;
}

interface AnnotationCapability {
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

interface AnnotationEvent {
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

interface ExportDocumentScope {
  saveAsCopy: () => TaskLike<ArrayBuffer>;
}

interface ExportCapability extends ExportDocumentScope {
  forDocument?: (documentId: string) => ExportDocumentScope;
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

interface PdfViewerContextType {
  viewerKey: string;
  viewerRef: RefObject<PDFViewerRef | null>;
  viewerState: ViewerState;
  currentPageByDocument: Record<string, number>;
  chatAnchorsByDocument: Record<string, DocumentChatAnchorRead[]>;
  isReady: boolean;
  onViewerReady: (registry: PluginRegistry) => void;
  refreshDocumentChatAnchors: (documentId: string) => Promise<void>;
  removeChatAnchorsForThread: (threadId: string) => void;
  openDocument: (document: DocumentRead) => Promise<void>;
  openLocalDocument: (file: File) => Promise<string | null>;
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

const PdfViewerContext = createContext<PdfViewerContextType | undefined>(
  undefined,
);

interface EmbedPdfDocumentState {
  id: string;
  name?: string;
  status: "loading" | "loaded" | "error";
  error: string | null;
}

interface EmbedPdfDocumentErrorEvent {
  documentId: string;
  message: string;
}

interface EmbedPdfRect {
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

interface EmbedPdfFormattedSelection {
  pageIndex: number;
  rect: EmbedPdfRect;
  segmentRects: EmbedPdfRect[];
}

interface EmbedPdfSelectionScope {
  getFormattedSelection: () => EmbedPdfFormattedSelection[];
  getSelectedText: () => {
    toPromise: () => Promise<string[]>;
  };
}

interface EmbedPdfSelectionCapability {
  forDocument: (documentId: string) => EmbedPdfSelectionScope;
  onSelectionChange: (
    listener: (event: {
      documentId: string;
      selection: unknown | null;
      modeId: string;
    }) => void,
  ) => () => void;
}

interface EmbedPdfPageWithSize {
  index: number;
  size: {
    width: number;
    height: number;
  };
}

interface ScopedScrollCapability {
  getSpreadPagesWithRotatedSize?: () => EmbedPdfPageWithSize[][];
  getRectPositionForPage: (
    pageIndex: number,
    rect: PdfViewportRect,
  ) => PdfViewportRect | null;
}

function toViewerDocument(
  document: EmbedPdfDocumentState,
): ViewerDocumentSnapshot {
  return {
    id: document.id,
    name: document.name,
    status: document.status,
    error: document.error,
  };
}

interface ViewerHighlightAnnotationRef {
  id: string;
  pageIndex: number;
  rect: ViewerRect;
  segmentRects: ViewerRect[];
}

interface ViewerRect {
  origin: {
    x: number;
    y: number;
  };
  size: {
    width: number;
    height: number;
  };
}

function toRect(region: RegionGeometry): ViewerRect | null {
  const bbox = region.bbox_2d;
  if (!bbox || bbox.length !== 4) {
    return null;
  }
  const [x0, y0, x1, y1] = bbox;
  if ([x0, y0, x1, y1].some((value) => !Number.isFinite(value))) {
    return null;
  }

  const left = Math.min(x0, x1);
  const top = Math.min(y0, y1);
  const right = Math.max(x0, x1);
  const bottom = Math.max(y0, y1);
  return {
    origin: { x: left, y: top },
    size: { width: right - left, height: bottom - top },
  };
}

function unionRects(rects: ViewerRect[]): ViewerRect | null {
  if (!rects.length) {
    return null;
  }
  const left = Math.min(...rects.map((rect) => rect.origin.x));
  const top = Math.min(...rects.map((rect) => rect.origin.y));
  const right = Math.max(
    ...rects.map((rect) => rect.origin.x + rect.size.width),
  );
  const bottom = Math.max(
    ...rects.map((rect) => rect.origin.y + rect.size.height),
  );
  return {
    origin: { x: left, y: top },
    size: { width: right - left, height: bottom - top },
  };
}

export function PdfViewerProvider({ children }: { children: ReactNode }) {
  const viewerRef = useRef<PDFViewerRef | null>(null);
  const docManagerRef = useRef<DocumentManagerCapability | null>(null);
  const annotationRef = useRef<AnnotationCapability | null>(null);
  const scrollRef = useRef<ScrollCapability | null>(null);
  const viewportRef = useRef<ViewportCapability | null>(null);
  const exportRef = useRef<ExportCapability | null>(null);
  const unsubscribeRef = useRef<(() => void)[]>([]);
  const autosaveTimersRef = useRef<Record<string, number>>({});
  const savingRef = useRef<Set<string>>(new Set());
  const dirtyAnnotationsRef = useRef<Set<string>>(new Set());
  const saveRequestedDuringInFlightRef = useRef<Set<string>>(new Set());
  const viewerDocumentsRef = useRef<ViewerState["documents"]>({});
  const hydratedProjectRef = useRef<string | null>(null);
  const openingRef = useRef<Set<string>>(new Set());
  const selectionRequestRef = useRef(0);
  const highlightRefs = useRef<Record<string, ViewerHighlightAnnotationRef[]>>(
    {},
  );
  const idMapRef = useRef<Map<string, string>>(new Map());
  const bufferCacheRef = useRef<Map<string, ArrayBuffer>>(new Map());
  const fileCacheRef = useRef<Map<string, File>>(new Map());

  const {
    apiUrl,
    projectId,
    projectDocuments,
    selectedDocumentIds,
    setSelectedDocumentIds,
    createProject,
    refreshProjectDocuments,
  } = useProject();
  const extractionSettings = useExtractionSettings();
  const { pendingSelection, setPendingSelection } = useSelection();

  const [viewerState, setViewerStateBase] =
    useState<ViewerState>(createViewerState());
  const [currentPageByDocument, setCurrentPageByDocument] = useState<
    Record<string, number>
  >({});
  const setViewerState = useCallback((update: SetStateAction<ViewerState>) => {
    setViewerStateBase((current) => {
      const next = typeof update === "function" ? update(current) : update;
      viewerDocumentsRef.current = next.documents;
      return next;
    });
  }, []);
  const [chatAnchorsByDocument, setChatAnchorsByDocument] = useState<
    Record<string, DocumentChatAnchorRead[]>
  >({});
  const [isReady, setIsReady] = useState(false);

  const viewerKey = projectId || "no-project";

  const clearSubscriptions = useCallback(() => {
    unsubscribeRef.current.forEach((unsubscribe: () => void) => unsubscribe());
    unsubscribeRef.current = [];
  }, []);

  const clearAutosaveTimers = useCallback(() => {
    Object.values(autosaveTimersRef.current).forEach((timerId) =>
      window.clearTimeout(timerId),
    );
    autosaveTimersRef.current = {};
    savingRef.current.clear();
    dirtyAnnotationsRef.current.clear();
    saveRequestedDuringInFlightRef.current.clear();
  }, []);

  const clearAnnotationAutosaveState = useCallback((documentId: string) => {
    const autosaveTimer = autosaveTimersRef.current[documentId];
    if (autosaveTimer) {
      window.clearTimeout(autosaveTimer);
      delete autosaveTimersRef.current[documentId];
    }
    dirtyAnnotationsRef.current.delete(documentId);
    saveRequestedDuringInFlightRef.current.delete(documentId);
  }, []);

  const setDocumentCurrentPage = useCallback(
    (documentId: string, pageNumber: number) => {
      if (!Number.isInteger(pageNumber) || pageNumber < 1) {
        return;
      }
      setCurrentPageByDocument((current) =>
        current[documentId] === pageNumber
          ? current
          : { ...current, [documentId]: pageNumber },
      );
    },
    [],
  );

  const seedDocumentCurrentPage = useCallback(
    (documentId: string | null | undefined) => {
      if (!documentId) {
        return;
      }
      const scroll = scrollRef.current;
      if (!scroll) {
        return;
      }
      try {
        const pageNumber = scroll.forDocument(documentId).getCurrentPage();
        setDocumentCurrentPage(documentId, pageNumber);
      } catch {
        // Scroll state may not exist until the drop-in viewer finishes layout.
      }
    },
    [setDocumentCurrentPage],
  );

  const hasPendingAnnotationSave = useCallback(
    (documentId: string): boolean =>
      dirtyAnnotationsRef.current.has(documentId) ||
      saveRequestedDuringInFlightRef.current.has(documentId),
    [],
  );

  const clearDocumentHighlights = useCallback((documentId?: string) => {
    const documentIds = documentId
      ? matchingViewerDocumentIds(
          documentId,
          [...Object.keys(highlightRefs.current), documentId],
          idMapRef.current,
        )
      : Object.keys(highlightRefs.current);
    const annotation = annotationRef.current;
    if (!annotation) {
      documentIds.forEach((id) => {
        delete highlightRefs.current[id];
      });
      return;
    }

    documentIds.forEach((id) => {
      const refs = highlightRefs.current[id] ?? [];
      if (!refs.length) {
        delete highlightRefs.current[id];
        return;
      }

      refs.forEach((ref) => {
        const scope = annotation.forDocument(id);
        if (scope.purgeAnnotation) {
          scope.purgeAnnotation(ref.pageIndex, ref.id);
        } else {
          annotation.purgeAnnotation?.(ref.pageIndex, ref.id, id);
        }
      });
      delete highlightRefs.current[id];
    });
  }, []);

  const restoreDocumentHighlights = useCallback(
    (documentId: string, refs: ViewerHighlightAnnotationRef[]) => {
      const annotation = annotationRef.current;
      if (!annotation || !refs.length) return;
      const scope = annotation.forDocument(documentId);
      const restored: ViewerHighlightAnnotationRef[] = [];

      refs.forEach((ref) => {
        const id = `math-reader-highlight-${crypto.randomUUID()}`;
        scope.createAnnotation(ref.pageIndex, {
          id,
          type: PdfAnnotationSubtype.HIGHLIGHT,
          pageIndex: ref.pageIndex,
          rect: ref.rect,
          segmentRects: ref.segmentRects,
          opacity: 0.32,
          strokeColor: "#f59e0b",
          contents: "Math Reader highlight",
          author: "Math Reader",
          custom: {
            source: "math-reader-highlight",
            transient: true,
          },
        });
        restored.push({ ...ref, id });
      });

      highlightRefs.current[documentId] = restored;
    },
    [],
  );

  const highlightOpenDocumentRegions = useCallback(
    (documentId: string, regions: RegionGeometry[]) => {
      clearDocumentHighlights(documentId);

      const annotation = annotationRef.current;
      if (!annotation || !regions.length) {
        return;
      }

      const normalized = regions
        .map((region) => ({
          pageIndex: region.page_index,
          rect: toRect(region),
        }))
        .filter(
          (
            item,
          ): item is {
            pageIndex: number;
            rect: ViewerRect;
          } => item.rect !== null,
        );
      if (!normalized.length) {
        return;
      }

      const scope = annotation.forDocument(documentId);
      const refs: ViewerHighlightAnnotationRef[] = [];
      const grouped = new Map<number, ViewerRect[]>();
      normalized.forEach(({ pageIndex, rect }) => {
        const existing = grouped.get(pageIndex) ?? [];
        existing.push(rect);
        grouped.set(pageIndex, existing);
      });

      grouped.forEach((segmentRects, pageIndex) => {
        const rect = unionRects(segmentRects);
        if (!rect) {
          return;
        }

        const id = `math-reader-highlight-${crypto.randomUUID()}`;
        scope.createAnnotation(pageIndex, {
          id,
          type: PdfAnnotationSubtype.HIGHLIGHT,
          pageIndex,
          rect,
          segmentRects,
          opacity: 0.32,
          strokeColor: "#f59e0b",
          contents: "Math Reader expanded selection",
          author: "Math Reader",
          custom: {
            source: "math-reader-highlight",
            transient: true,
          },
        });
        refs.push({ id, pageIndex, rect, segmentRects });
      });
      highlightRefs.current[documentId] = refs;
    },
    [clearDocumentHighlights],
  );

  const scrollDocumentToPage = useCallback(
    (documentId: string, pageIndex: number) => {
      if (!Number.isInteger(pageIndex) || pageIndex < 0) {
        return;
      }
      const scroll = scrollRef.current;
      if (!scroll) {
        return;
      }
      const scope = scroll.forDocument?.(documentId) ?? scroll;
      scope.scrollToPage({
        pageNumber: pageIndex + 1,
        behavior: "smooth",
        alignX: 50,
        alignY: 50,
      });
    },
    [],
  );

  const saveDocumentAnnotations = useCallback(
    async (viewerDocumentId: string) => {
      const exportApi = exportRef.current;
      const annotation = annotationRef.current;
      const backendDocumentId =
        idMapRef.current.get(viewerDocumentId) ?? viewerDocumentId;
      if (!exportApi || !annotation || !backendDocumentId) return;
      if (savingRef.current.has(viewerDocumentId)) {
        saveRequestedDuringInFlightRef.current.add(viewerDocumentId);
        return;
      }

      const uploadStatus =
        viewerDocumentsRef.current[viewerDocumentId]?.uploadStatus;
      if (uploadStatus === "uploading" || uploadStatus === "error") {
        return;
      }

      savingRef.current.add(viewerDocumentId);
      setViewerState((current) =>
        upsertViewerDocument(current, {
          ...current.documents[viewerDocumentId],
          id: viewerDocumentId,
          status: current.documents[viewerDocumentId]?.status ?? "loaded",
          error: current.documents[viewerDocumentId]?.error ?? null,
          annotationSaveStatus: "saving",
        }),
      );

      const transientRefs = highlightRefs.current[viewerDocumentId] ?? [];
      if (transientRefs.length) {
        clearDocumentHighlights(viewerDocumentId);
      }

      try {
        dirtyAnnotationsRef.current.delete(viewerDocumentId);
        saveRequestedDuringInFlightRef.current.delete(viewerDocumentId);

        const annotationScope = annotation.forDocument(viewerDocumentId);
        if (annotationScope.commit) {
          await taskToPromise(annotationScope.commit());
        }
        const exportScope =
          exportApi.forDocument?.(viewerDocumentId) ?? exportApi;
        const arrayBuffer = await taskToPromise(exportScope.saveAsCopy());
        const file = new File(
          [new Blob([arrayBuffer], { type: "application/pdf" })],
          `${backendDocumentId}-annotated.pdf`,
          { type: "application/pdf" },
        );
        const metadata = await saveAnnotatedDocumentPdf(
          apiUrl,
          backendDocumentId,
          file,
        );

        setViewerState((current) =>
          upsertViewerDocument(current, {
            ...current.documents[viewerDocumentId],
            id: viewerDocumentId,
            status: current.documents[viewerDocumentId]?.status ?? "loaded",
            error: current.documents[viewerDocumentId]?.error ?? null,
            annotationSaveStatus: "saved",
            annotationRevision: metadata.annotation_revision,
          }),
        );
      } catch (error) {
        const message =
          error instanceof Error ? error.message : "Annotation save failed.";
        setViewerState((current) =>
          upsertViewerDocument(current, {
            ...current.documents[viewerDocumentId],
            id: viewerDocumentId,
            status: current.documents[viewerDocumentId]?.status ?? "loaded",
            error: current.documents[viewerDocumentId]?.error ?? null,
            annotationSaveStatus: "error",
          }),
        );
        toast.error("Annotation save failed", { description: message });
      } finally {
        if (transientRefs.length) {
          restoreDocumentHighlights(viewerDocumentId, transientRefs);
        }
        savingRef.current.delete(viewerDocumentId);
        const currentUploadStatus =
          viewerDocumentsRef.current[viewerDocumentId]?.uploadStatus;
        if (
          hasPendingAnnotationSave(viewerDocumentId) &&
          currentUploadStatus !== "uploading" &&
          currentUploadStatus !== "error"
        ) {
          const autosaveTimer = autosaveTimersRef.current[viewerDocumentId];
          if (autosaveTimer) {
            window.clearTimeout(autosaveTimer);
            delete autosaveTimersRef.current[viewerDocumentId];
          }
          void saveDocumentAnnotations(viewerDocumentId);
        }
      }
    },
    [
      apiUrl,
      clearDocumentHighlights,
      hasPendingAnnotationSave,
      restoreDocumentHighlights,
      setViewerState,
    ],
  );

  const scheduleAnnotationAutosave = useCallback(
    (documentId: string) => {
      dirtyAnnotationsRef.current.add(documentId);
      const existing = autosaveTimersRef.current[documentId];
      if (existing) {
        window.clearTimeout(existing);
      }
      autosaveTimersRef.current[documentId] = window.setTimeout(() => {
        delete autosaveTimersRef.current[documentId];
        void saveDocumentAnnotations(documentId);
      }, ANNOTATION_AUTOSAVE_DELAY_MS);
    },
    [saveDocumentAnnotations],
  );

  const refreshDocumentChatAnchors = useCallback(
    async (documentId: string) => {
      const backendDocumentId = idMapRef.current.get(documentId) ?? documentId;
      if (!apiUrl || !backendDocumentId) return;
      try {
        const anchors = await listDocumentChatAnchors(
          apiUrl,
          backendDocumentId,
        );
        setChatAnchorsByDocument((current) => ({
          ...current,
          [backendDocumentId]: anchors,
          [documentId]: anchors,
        }));
      } catch (error) {
        console.error(error);
      }
    },
    [apiUrl],
  );

  const removeChatAnchorsForThread = useCallback((threadId: string) => {
    setChatAnchorsByDocument((current) =>
      removeChatAnchorsForThreadFromCache(current, threadId),
    );
  }, []);

  const syncFromManager = useCallback(() => {
    const docManager = docManagerRef.current;
    if (!docManager) return;

    const openDocuments = docManager.getOpenDocuments();
    let nextState = applyViewerDocumentOrder(
      createViewerState(),
      docManager.getDocumentOrder(),
    );
    nextState = applyViewerActiveDocument(
      nextState,
      docManager.getActiveDocumentId(),
    );

    setViewerState((current) => {
      openDocuments.forEach((document) => {
        const existing = current.documents[document.id];
        nextState = upsertViewerDocument(nextState, {
          ...toViewerDocument(document),
          uploadStatus: existing?.uploadStatus,
          annotationSaveStatus: existing?.annotationSaveStatus,
          annotationRevision: existing?.annotationRevision,
        });
      });
      return nextState;
    });
    if (
      nextState.openDocumentIds.length > 0 ||
      hydratedProjectRef.current === projectId ||
      selectedDocumentIds.length === 0
    ) {
      const resolvedIds = nextState.openDocumentIds.map(
        (id) => idMapRef.current.get(id) ?? id,
      );
      setSelectedDocumentIds(resolvedIds);
    }
  }, [
    projectId,
    selectedDocumentIds.length,
    setSelectedDocumentIds,
    setViewerState,
  ]);

  const syncResolvedDocumentSelection = useCallback(() => {
    const docManager = docManagerRef.current;
    if (!docManager) return;

    setSelectedDocumentIds(
      docManager.getDocumentOrder().map((id) => idMapRef.current.get(id) ?? id),
    );
  }, [setSelectedDocumentIds]);

  const registerDocumentError = useCallback(
    (event: EmbedPdfDocumentErrorEvent) => {
      setViewerState((current) =>
        upsertViewerDocument(current, {
          id: event.documentId,
          name: current.documents[event.documentId]?.name,
          status: "error",
          error: event.message,
        }),
      );
      toast.error("Failed to load PDF", {
        description: event.message,
      });
    },
    [setViewerState],
  );

  const clearPendingSelectionForDocument = useCallback(
    (documentId: string) => {
      selectionRequestRef.current += 1;
      clearDocumentHighlights(documentId);
      setPendingSelection((current) =>
        current &&
        viewerDocumentIdMatches(
          current.document_id,
          documentId,
          idMapRef.current,
        )
          ? null
          : current,
      );
    },
    [clearDocumentHighlights, setPendingSelection],
  );

  const syncPendingSelection = useCallback(
    async (
      capability: EmbedPdfSelectionCapability,
      documentId: string,
      hasSelection: boolean,
    ) => {
      if (!hasSelection) {
        clearPendingSelectionForDocument(documentId);
        return;
      }

      const requestId = selectionRequestRef.current + 1;
      selectionRequestRef.current = requestId;

      try {
        const scope = capability.forDocument(documentId);
        const formattedSelections = scope.getFormattedSelection();
        const textSegments = await scope.getSelectedText().toPromise();

        if (selectionRequestRef.current !== requestId) {
          return;
        }

        const rawSelection = buildPendingSelectionFromEmbedPdf(
          documentId,
          formattedSelections,
          textSegments,
          viewerDocumentsRef.current[documentId]?.name,
        );

        if (!rawSelection) {
          clearPendingSelectionForDocument(documentId);
          return;
        }

        // Resolve the raw document ID through the viewer id map.
        const resolvedDocId = idMapRef.current.get(documentId) ?? documentId;

        // Try to resolve through the backend alignment index.
        try {
          const resolved = await resolveDocumentSelection(
            apiUrl,
            resolvedDocId,
            {
              pages: rawSelection.pages,
              text: rawSelection.text,
            },
          );

          if (selectionRequestRef.current !== requestId) {
            return;
          }

          if (resolved.selection_expansion) {
            highlightOpenDocumentRegions(
              rawSelection.document_id,
              normalizeRegions(resolved.line_regions),
            );
          } else {
            clearDocumentHighlights(rawSelection.document_id);
          }

          setPendingSelection((current) => {
            if (selectionRequestRef.current !== requestId) {
              return current;
            }
            return pendingSelectionFromResolvedSelection(
              rawSelection,
              resolvedDocId,
              resolved,
            );
          });
        } catch {
          if (selectionRequestRef.current !== requestId) {
            return;
          }
          clearDocumentHighlights(rawSelection.document_id);
          setPendingSelection((current) => {
            if (selectionRequestRef.current !== requestId) {
              return current;
            }
            return pendingSelectionFromResolutionFailure(
              rawSelection,
              resolvedDocId,
            );
          });
          toast.error("Selection resolution failed", {
            description:
              "Using raw PDF text because OCR or alignment is unavailable.",
          });
        }
      } catch {
        if (selectionRequestRef.current !== requestId) {
          return;
        }
        clearPendingSelectionForDocument(documentId);
      }
    },
    [
      apiUrl,
      clearDocumentHighlights,
      clearPendingSelectionForDocument,
      highlightOpenDocumentRegions,
      setPendingSelection,
    ],
  );

  const onViewerReady = useCallback(
    (registry: PluginRegistry) => {
      clearSubscriptions();

      const plugin = registry.getPlugin("document-manager") as {
        provides(): DocumentManagerCapability;
      } | null;
      const docManager = plugin?.provides();
      if (!docManager) {
        toast.error("PDF viewer failed to initialize document manager.");
        return;
      }

      docManagerRef.current = docManager;
      setIsReady(true);

      const selectionCapability = (
        registry.getPlugin("selection") as {
          provides(): EmbedPdfSelectionCapability;
        } | null
      )?.provides();
      annotationRef.current =
        (
          registry.getPlugin("annotation") as {
            provides(): AnnotationCapability;
          } | null
        )?.provides() ?? null;
      scrollRef.current =
        (
          registry.getPlugin("scroll") as {
            provides(): ScrollCapability;
          } | null
        )?.provides() ?? null;
      viewportRef.current =
        (
          registry.getPlugin("viewport") as {
            provides(): ViewportCapability;
          } | null
        )?.provides() ?? null;
      exportRef.current =
        (
          registry.getPlugin("export") as {
            provides(): ExportCapability;
          } | null
        )?.provides() ?? null;

      const annotationCapability = annotationRef.current;
      const scrollCapability = scrollRef.current;
      const unsubscribeAnnotation = annotationCapability?.onAnnotationEvent?.(
        (event) => {
          if (event.type === "loaded") return;
          const custom =
            event.annotation?.custom ?? event.annotation?.object?.custom;
          if (custom?.transient) return;
          const eventDocumentId =
            event.documentId ?? docManagerRef.current?.getActiveDocumentId();
          if (!eventDocumentId) return;
          scheduleAnnotationAutosave(eventDocumentId);
        },
      );
      const unsubscribePageChange = scrollCapability?.onPageChange?.(
        (event) => {
          setDocumentCurrentPage(event.documentId, event.pageNumber);
        },
      );
      const unsubscribeLayoutReady = scrollCapability?.onLayoutReady?.(
        (event) => {
          setDocumentCurrentPage(event.documentId, event.pageNumber);
        },
      );

      unsubscribeRef.current = [
        docManager.onDocumentOpened((document) => {
          syncFromManager();
          seedDocumentCurrentPage(document.id);
        }),
        docManager.onDocumentClosed((documentId) => {
          clearPendingSelectionForDocument(documentId);
          clearDocumentHighlights(documentId);
          clearAnnotationAutosaveState(documentId);
          setCurrentPageByDocument((current) => {
            const next = { ...current };
            delete next[documentId];
            return next;
          });
          setViewerState((current) =>
            applyViewerClosedDocument(current, documentId),
          );
          setChatAnchorsByDocument((current) => {
            const next = { ...current };
            delete next[documentId];
            const backendDocumentId = idMapRef.current.get(documentId);
            if (backendDocumentId) delete next[backendDocumentId];
            return next;
          });
          syncFromManager();
        }),
        docManager.onActiveDocumentChanged(() => {
          syncFromManager();
          seedDocumentCurrentPage(docManager.getActiveDocumentId());
        }),
        docManager.onDocumentOrderChanged(() => syncFromManager()),
        docManager.onDocumentError((event: EmbedPdfDocumentErrorEvent) => {
          registerDocumentError(event);
          syncFromManager();
        }),
        ...(selectionCapability
          ? [
              selectionCapability.onSelectionChange((event) => {
                void syncPendingSelection(
                  selectionCapability,
                  event.documentId,
                  event.selection !== null,
                );
              }),
            ]
          : []),
        ...(unsubscribeAnnotation ? [unsubscribeAnnotation] : []),
        ...(unsubscribePageChange ? [unsubscribePageChange] : []),
        ...(unsubscribeLayoutReady ? [unsubscribeLayoutReady] : []),
      ];

      syncFromManager();
      seedDocumentCurrentPage(docManager.getActiveDocumentId());
    },
    [
      clearDocumentHighlights,
      clearAnnotationAutosaveState,
      clearPendingSelectionForDocument,
      clearSubscriptions,
      registerDocumentError,
      scheduleAnnotationAutosave,
      seedDocumentCurrentPage,
      setDocumentCurrentPage,
      setViewerState,
      syncFromManager,
      syncPendingSelection,
    ],
  );

  const openDocument = useCallback(
    async (document: DocumentRead) => {
      const docManager = docManagerRef.current;
      if (!docManager) {
        toast.error("PDF viewer is still initializing.");
        return;
      }
      if (docManager.isDocumentOpen(document.id)) {
        docManager.setActiveDocument(document.id);
        syncFromManager();
        return;
      }
      if (openingRef.current.has(document.id)) {
        return;
      }

      openingRef.current.add(document.id);
      const nextOrder = [...docManager.getDocumentOrder(), document.id];
      setViewerState((current) =>
        upsertViewerDocument(applyViewerDocumentOrder(current, nextOrder), {
          id: document.id,
          name: document.title,
          status: "loading",
          error: null,
        }),
      );
      setSelectedDocumentIds(nextOrder);

      try {
        const buffer = await getDocumentPdfBuffer(document.id, apiUrl);
        await taskToPromise(
          docManager.openDocumentBuffer({
            buffer,
            name: document.title,
            documentId: document.id,
            autoActivate: true,
          }),
        );
        syncFromManager();
        await refreshDocumentChatAnchors(document.id);
      } catch (error) {
        const message =
          error instanceof Error ? error.message : "Unable to open the PDF.";
        setViewerState((current) =>
          upsertViewerDocument(current, {
            id: document.id,
            name: document.title,
            status: "error",
            error: message,
          }),
        );
        syncFromManager();
        toast.error("Failed to open PDF", {
          description: message,
        });
      } finally {
        openingRef.current.delete(document.id);
      }
    },
    [
      apiUrl,
      refreshDocumentChatAnchors,
      setSelectedDocumentIds,
      setViewerState,
      syncFromManager,
    ],
  );

  const openLocalDocument = useCallback(
    async (file: File): Promise<string | null> => {
      const docManager = docManagerRef.current;
      if (!docManager) {
        toast.error("PDF viewer is still initializing.");
        return null;
      }

      if (!projectId) {
        try {
          const desiredName = projectNameFromFileName(file.name);
          let project = await getProjectByName(apiUrl, desiredName);
          if (!project) {
            try {
              project = await createProject(desiredName);
            } catch (error) {
              if (isApiErrorCode(error, "project_name_conflict")) {
                project = await getProjectByName(apiUrl, desiredName);
              }
              if (!project) throw error;
            }
          }
          const document = await uploadProjectDocument(
            apiUrl,
            project.id,
            file,
            file.name,
            extractionSettings,
          );
          refreshProjectDocuments(project.id);
          setSelectedDocumentIds([document.id]);
          if (isDocumentRetryableFailure(document)) {
            toast.warning("PDF saved, OCR could not be queued", {
              description: `${file.name} is synced to the project. Retry OCR from the document list.`,
            });
          } else {
            toast.success("Upload complete", {
              description: `${file.name} is now synced to the project.`,
            });
          }
          return document.id;
        } catch (error) {
          const message =
            error instanceof Error ? error.message : "Upload failed.";
          toast.error("Upload failed", {
            description: message,
          });
          return null;
        }
      }

      const tempId = crypto.randomUUID();

      try {
        const buffer = await file.arrayBuffer();
        bufferCacheRef.current.set(tempId, buffer);
        fileCacheRef.current.set(tempId, file);

        const nextOrder = [...docManager.getDocumentOrder(), tempId];
        setViewerState((current) =>
          upsertViewerDocument(applyViewerDocumentOrder(current, nextOrder), {
            id: tempId,
            name: file.name,
            status: "loading",
            error: null,
            uploadStatus: "uploading",
          }),
        );
        setSelectedDocumentIds(nextOrder);

        await taskToPromise(
          docManager.openDocumentBuffer({
            buffer,
            name: file.name,
            documentId: tempId,
            autoActivate: true,
          }),
        );

        syncFromManager();

        // Fire-and-forget background upload.
        void uploadProjectDocument(
          apiUrl,
          projectId,
          file,
          file.name,
          extractionSettings,
        )
          .then((doc) => {
            idMapRef.current.set(tempId, doc.id);
            setViewerState((current) =>
              upsertViewerDocument(current, {
                id: tempId,
                name: current.documents[tempId]?.name ?? file.name,
                status: current.documents[tempId]?.status ?? "loaded",
                error: null,
                uploadStatus: "synced",
              }),
            );
            refreshProjectDocuments(projectId);
            if (isDocumentRetryableFailure(doc)) {
              toast.warning("PDF saved, OCR could not be queued", {
                description: `${file.name} is synced to the project. Retry OCR from the document list.`,
              });
            } else {
              toast.success("Upload complete", {
                description: `${file.name} is now synced to the project.`,
              });
            }
            syncResolvedDocumentSelection();
            void refreshDocumentChatAnchors(tempId);
            if (hasPendingAnnotationSave(tempId)) {
              scheduleAnnotationAutosave(tempId);
            }
          })
          .catch((error) => {
            const message =
              error instanceof Error ? error.message : "Upload failed.";
            setViewerState((current) =>
              upsertViewerDocument(current, {
                id: tempId,
                name: current.documents[tempId]?.name ?? file.name,
                status: current.documents[tempId]?.status ?? "loaded",
                error: null,
                uploadStatus: "error",
              }),
            );
            refreshProjectDocuments(projectId);
            toast.error("Upload failed", {
              description: `The PDF is viewable locally, but backend upload failed. ${message}`,
            });
          });

        return tempId;
      } catch (error) {
        const message =
          error instanceof Error ? error.message : "Unable to open the PDF.";
        setViewerState((current) =>
          upsertViewerDocument(current, {
            id: tempId,
            name: file.name,
            status: "error",
            error: message,
            uploadStatus: "error",
          }),
        );
        syncFromManager();
        toast.error("Failed to open PDF", { description: message });
        return null;
      }
    },
    [
      apiUrl,
      createProject,
      extractionSettings,
      hasPendingAnnotationSave,
      projectId,
      refreshDocumentChatAnchors,
      refreshProjectDocuments,
      scheduleAnnotationAutosave,
      setSelectedDocumentIds,
      setViewerState,
      syncResolvedDocumentSelection,
      syncFromManager,
    ],
  );

  const retryUpload = useCallback(
    (viewerDocumentId: string) => {
      const file = fileCacheRef.current.get(viewerDocumentId);
      if (!file || !projectId) return;

      setViewerState((current) =>
        upsertViewerDocument(current, {
          id: viewerDocumentId,
          name: current.documents[viewerDocumentId]?.name ?? file.name,
          status: current.documents[viewerDocumentId]?.status ?? "loaded",
          error: null,
          uploadStatus: "uploading",
        }),
      );

      void uploadProjectDocument(
        apiUrl,
        projectId,
        file,
        file.name,
        extractionSettings,
      )
        .then((doc) => {
          idMapRef.current.set(viewerDocumentId, doc.id);
          setViewerState((current) =>
            upsertViewerDocument(current, {
              id: viewerDocumentId,
              name: current.documents[viewerDocumentId]?.name ?? file.name,
              status: current.documents[viewerDocumentId]?.status ?? "loaded",
              error: null,
              uploadStatus: "synced",
            }),
          );
          refreshProjectDocuments(projectId);
          if (isDocumentRetryableFailure(doc)) {
            toast.warning("PDF saved, OCR could not be queued", {
              description: `${file.name} is synced to the project. Retry OCR from the document list.`,
            });
          } else {
            toast.success("Upload complete", {
              description: `${file.name} is now synced to the project.`,
            });
          }
          syncResolvedDocumentSelection();
          void refreshDocumentChatAnchors(viewerDocumentId);
          if (hasPendingAnnotationSave(viewerDocumentId)) {
            scheduleAnnotationAutosave(viewerDocumentId);
          }
        })
        .catch((error) => {
          const message =
            error instanceof Error ? error.message : "Upload failed.";
          setViewerState((current) =>
            upsertViewerDocument(current, {
              id: viewerDocumentId,
              name: current.documents[viewerDocumentId]?.name ?? file.name,
              status: current.documents[viewerDocumentId]?.status ?? "loaded",
              error: null,
              uploadStatus: "error",
            }),
          );
          refreshProjectDocuments(projectId);
          toast.error("Upload failed", {
            description: message,
          });
        });
    },
    [
      apiUrl,
      extractionSettings,
      hasPendingAnnotationSave,
      projectId,
      refreshDocumentChatAnchors,
      refreshProjectDocuments,
      scheduleAnnotationAutosave,
      setViewerState,
      syncResolvedDocumentSelection,
    ],
  );

  const resolveDocumentId = useCallback(
    (viewerId: string): string => idMapRef.current.get(viewerId) ?? viewerId,
    [],
  );

  const getPageRectContentPosition = useCallback(
    (
      documentId: string,
      pageIndex: number,
      rect: PdfViewportRect,
    ): PdfViewportRect | null => {
      if (!Number.isInteger(pageIndex) || pageIndex < 0) {
        return null;
      }
      const scroll = scrollRef.current;
      if (!scroll) {
        return null;
      }

      try {
        const scrollScope = scroll.forDocument(
          documentId,
        ) as ScopedScrollCapability;
        const position = scrollScope.getRectPositionForPage(pageIndex, rect);
        if (!position) {
          return null;
        }
        return position;
      } catch {
        return null;
      }
    },
    [],
  );

  const getPageContentBounds = useCallback(
    (documentId: string, pageIndex: number): PdfViewportRect | null => {
      if (!Number.isInteger(pageIndex) || pageIndex < 0) {
        return null;
      }
      const scroll = scrollRef.current;
      if (!scroll) {
        return null;
      }

      try {
        const scrollScope = scroll.forDocument(
          documentId,
        ) as ScopedScrollCapability;
        const pages = scrollScope.getSpreadPagesWithRotatedSize?.().flat();
        const page = pages?.find((candidate) => candidate.index === pageIndex);
        if (!page) {
          return null;
        }

        return scrollScope.getRectPositionForPage(pageIndex, {
          origin: { x: 0, y: 0 },
          size: page.size,
        });
      } catch {
        return null;
      }
    },
    [],
  );

  const subscribeToPdfViewportChanges = useCallback(
    (documentId: string, listener: () => void): (() => void) => {
      const subscriptions: Array<() => void> = [];
      const scroll = scrollRef.current;
      const viewport = viewportRef.current;

      const subscribe = (unsubscribe: (() => void) | undefined) => {
        if (unsubscribe) {
          subscriptions.push(unsubscribe);
        }
      };

      const notifyIfMatchingDocument = (event: { documentId: string }) => {
        if (event.documentId === documentId) {
          listener();
        }
      };

      subscribe(scroll?.onScroll?.(notifyIfMatchingDocument));
      subscribe(scroll?.onLayoutChange?.(notifyIfMatchingDocument));
      subscribe(scroll?.onLayoutReady?.(notifyIfMatchingDocument));
      subscribe(viewport?.onViewportChange?.(notifyIfMatchingDocument));
      subscribe(viewport?.onScrollChange?.(notifyIfMatchingDocument));
      subscribe(viewport?.onViewportResize?.(notifyIfMatchingDocument));

      return () => {
        subscriptions.forEach((unsubscribe) => unsubscribe());
      };
    },
    [],
  );

  const highlightDocumentRegions = useCallback(
    async (
      documentId: string,
      regions: RegionGeometry[],
      options?: { pageIndices?: number[] },
    ) => {
      const docManager = docManagerRef.current;
      const annotation = annotationRef.current;
      if (!docManager) {
        toast.error("PDF viewer is still initializing.");
        return;
      }

      const normalized = regions
        .map((region) => ({
          pageIndex: region.page_index,
          rect: toRect(region),
        }))
        .filter(
          (
            item,
          ): item is {
            pageIndex: number;
            rect: ViewerRect;
          } => item.rect !== null,
        );

      const firstPageIndex =
        normalized[0]?.pageIndex ??
        options?.pageIndices?.find((pageIndex) => Number.isInteger(pageIndex));

      if (!docManager.isDocumentOpen(documentId)) {
        const document = projectDocuments.find(
          (item) => item.id === documentId,
        );
        if (!document) {
          toast.error("Document is not available in the current project.");
          return;
        }
        await openDocument(document);
      }

      docManager.setActiveDocument(documentId);
      clearDocumentHighlights(documentId);
      setViewerState((current) =>
        applyViewerActiveDocument(current, documentId),
      );

      if (!normalized.length) {
        if (firstPageIndex !== undefined) {
          scrollDocumentToPage(documentId, firstPageIndex);
          toast.warning("No usable highlight geometry was available.");
          return;
        }
        toast.error("No usable highlight geometry was available.");
        return;
      }

      if (!annotation) {
        if (firstPageIndex !== undefined) {
          scrollDocumentToPage(documentId, firstPageIndex);
        }
        toast.error("PDF annotations are still initializing.");
        return;
      }

      const scope = annotation.forDocument(documentId);
      const refs: ViewerHighlightAnnotationRef[] = [];
      const grouped = new Map<number, ViewerRect[]>();
      normalized.forEach(({ pageIndex, rect }) => {
        const existing = grouped.get(pageIndex) ?? [];
        existing.push(rect);
        grouped.set(pageIndex, existing);
      });

      grouped.forEach((segmentRects, pageIndex) => {
        const rect = unionRects(segmentRects);
        if (!rect) {
          return;
        }

        const id = `math-reader-highlight-${crypto.randomUUID()}`;
        scope.createAnnotation(pageIndex, {
          id,
          type: PdfAnnotationSubtype.HIGHLIGHT,
          pageIndex,
          rect,
          segmentRects,
          opacity: 0.32,
          strokeColor: "#f59e0b",
          contents: "Math Reader highlight",
          author: "Math Reader",
          custom: {
            source: "math-reader-highlight",
            transient: true,
          },
        });
        refs.push({ id, pageIndex, rect, segmentRects });
      });

      highlightRefs.current[documentId] = refs;
      if (firstPageIndex !== undefined) {
        scrollDocumentToPage(documentId, firstPageIndex);
      }
    },
    [
      clearDocumentHighlights,
      openDocument,
      projectDocuments,
      scrollDocumentToPage,
      setViewerState,
    ],
  );

  const activateDocument = useCallback(
    (documentId: string) => {
      const docManager = docManagerRef.current;
      if (!docManager || !docManager.isDocumentOpen(documentId)) {
        return;
      }
      docManager.setActiveDocument(documentId);
      setViewerState((current) =>
        applyViewerActiveDocument(current, documentId),
      );
    },
    [setViewerState],
  );

  const closeDocument = useCallback(
    async (documentId: string) => {
      const docManager = docManagerRef.current;
      if (!docManager || !docManager.isDocumentOpen(documentId)) {
        return;
      }
      await taskToPromise(docManager.closeDocument(documentId));
      idMapRef.current.delete(documentId);
      bufferCacheRef.current.delete(documentId);
      fileCacheRef.current.delete(documentId);
      syncFromManager();
    },
    [syncFromManager],
  );

  const isDocumentOpen = useCallback(
    (documentId: string) => viewerState.openDocumentIds.includes(documentId),
    [viewerState.openDocumentIds],
  );

  useEffect(() => {
    clearSubscriptions();
    clearAutosaveTimers();
    docManagerRef.current = null;
    exportRef.current = null;
    scrollRef.current = null;
    viewportRef.current = null;
    openingRef.current.clear();
    hydratedProjectRef.current = null;
    selectionRequestRef.current += 1;
    setPendingSelection(null);
    setIsReady(false);
    annotationRef.current = null;
    highlightRefs.current = {};
    idMapRef.current.clear();
    bufferCacheRef.current.clear();
    fileCacheRef.current.clear();
    viewerDocumentsRef.current = {};
    setChatAnchorsByDocument({});
    setCurrentPageByDocument({});
    setViewerState(createViewerState());
  }, [
    clearAutosaveTimers,
    clearSubscriptions,
    projectId,
    setPendingSelection,
    setViewerState,
  ]);

  useEffect(() => {
    if (!isReady || hydratedProjectRef.current === projectId) {
      return;
    }
    if (!selectedDocumentIds.length) {
      hydratedProjectRef.current = projectId;
      return;
    }

    const bootstrapDocuments = projectDocuments.filter((document) =>
      selectedDocumentIds.includes(document.id),
    );
    if (!bootstrapDocuments.length) {
      return;
    }

    hydratedProjectRef.current = projectId;
    void (async () => {
      for (const document of bootstrapDocuments) {
        // Hydrate URL-selected documents back into viewer tabs on initial load.
        await openDocument(document);
      }
    })();
  }, [isReady, openDocument, projectDocuments, projectId, selectedDocumentIds]);

  useEffect(
    () => () => {
      clearSubscriptions();
      clearAutosaveTimers();
    },
    [clearAutosaveTimers, clearSubscriptions],
  );

  useEffect(() => {
    if (
      pendingSelection &&
      !hasOpenViewerDocument(
        viewerState.openDocumentIds,
        pendingSelection.document_id,
        idMapRef.current,
      )
    ) {
      setPendingSelection(null);
    }
  }, [pendingSelection, setPendingSelection, viewerState.openDocumentIds]);

  const value = useMemo(
    () => ({
      viewerKey,
      viewerRef,
      viewerState,
      currentPageByDocument,
      chatAnchorsByDocument,
      isReady,
      onViewerReady,
      refreshDocumentChatAnchors,
      removeChatAnchorsForThread,
      openDocument,
      openLocalDocument,
      retryUpload,
      activateDocument,
      closeDocument,
      isDocumentOpen,
      resolveDocumentId,
      setDocumentCurrentPage,
      getPageRectContentPosition,
      getPageContentBounds,
      subscribeToPdfViewportChanges,
      highlightDocumentRegions,
      clearDocumentHighlights,
    }),
    [
      activateDocument,
      chatAnchorsByDocument,
      clearDocumentHighlights,
      closeDocument,
      currentPageByDocument,
      getPageContentBounds,
      getPageRectContentPosition,
      highlightDocumentRegions,
      isDocumentOpen,
      isReady,
      onViewerReady,
      openDocument,
      openLocalDocument,
      refreshDocumentChatAnchors,
      removeChatAnchorsForThread,
      retryUpload,
      resolveDocumentId,
      setDocumentCurrentPage,
      subscribeToPdfViewportChanges,
      viewerKey,
      viewerState,
    ],
  );

  return (
    <PdfViewerContext.Provider value={value}>
      {children}
    </PdfViewerContext.Provider>
  );
}

export function usePdfViewer() {
  const context = useContext(PdfViewerContext);
  if (!context) {
    throw new Error("usePdfViewer must be used within a PdfViewerProvider");
  }
  return context;
}
