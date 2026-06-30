import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type RefObject,
} from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";
import type { PDFViewerRef } from "@embedpdf/react-pdf-viewer";
import { toast } from "sonner";

import { getDocumentPdfBuffer, type DocumentRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import {
  pdfOpenFailedError,
  pdfViewerUnavailableError,
  toastablePdfAdapterError,
} from "./pdf-adapter-errors";
import {
  pdfOpenErrorMessage,
  syncFromManagerSafely,
} from "./pdf-open-helpers";
import {
  taskToPromise,
  type AnnotationAutosaveCapabilities,
  type AnnotationCapability,
  type DocumentManagerCapability,
  type ExportCapability,
  type PluginRegistry,
} from "./embedpdf-capabilities";
import { useViewerDocumentControls } from "./use-viewer-document-controls";
import { useViewerDocumentGeometry } from "./use-viewer-document-geometry";
import { useViewerDocuments } from "./use-viewer-documents";
import { useViewerRegistry } from "./use-viewer-registry";
import type {
  AnnotationAutosaveAdapterPort,
  CitationHighlightAdapterPort,
  LocalBufferOpenInput,
  OpenDocumentOptions,
  PdfAdapterActions,
  PdfAnnotationEvent,
  PdfAdapterState,
  PdfSelectionChange,
  ScrollPageTargetOptions,
  TransientAnnotationAdapterPort,
} from "./types";

type AdapterRunState = {
  currentRunToken: () => number;
  invalidate: () => void;
  isRunTokenActive: (token: number) => boolean;
};

type InFlightBackendDocumentOpen = {
  promise: Promise<void>;
  token: number;
};

interface UseEmbedPdfAdapterOptions {
  apiUrl: string;
  handleAnnotationEvent: (
    event: PdfAnnotationEvent,
    fallbackDocumentId?: string | null,
  ) => void;
  projectId: string;
  syncPendingSelection: (change: PdfSelectionChange) => Promise<void>;
}

export function useEmbedPdfAdapterRuntime() {
  const viewerRef = useRef<PDFViewerRef | null>(null);
  const docManagerRef = useRef<DocumentManagerCapability | null>(null);
  const annotationRef = useRef<AnnotationCapability | null>(null);
  const annotationAutosaveRef = useRef<AnnotationAutosaveCapabilities | null>(
    null,
  );
  const scrollRef = useRef<ScrollCapability | null>(null);
  const viewportRef = useRef<ViewportCapability | null>(null);
  const exportRef = useRef<ExportCapability | null>(null);
  const runTokenRef = useRef(0);
  const bufferCacheRef = useRef<Map<string, ArrayBuffer>>(new Map());
  const [isReady, setIsReady] = useState(false);

  const viewerDocuments = useViewerDocuments({ scrollRef });

  const runState = useMemo<AdapterRunState>(
    () => ({
      currentRunToken: () => runTokenRef.current,
      invalidate: () => {
        runTokenRef.current += 1;
      },
      isRunTokenActive: (token: number) => runTokenRef.current === token,
    }),
    [],
  );

  const runtime = {
    ...viewerDocuments,
    annotationAutosaveRef,
    annotationRef,
    bufferCacheRef,
    docManagerRef,
    exportRef,
    isReady,
    runState,
    scrollRef,
    setIsReady,
    viewerRef,
    viewportRef,
  };
  return runtime;
}

export type PdfAdapterRuntime = ReturnType<typeof useEmbedPdfAdapterRuntime>;

function useBackendDocumentOpen({
  apiUrl,
  docManagerRef,
  restoreDocumentPage,
  runState,
  syncFromManager,
}: {
  apiUrl: string;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  restoreDocumentPage: (documentId: string, pageNumber: number) => void;
  runState: AdapterRunState;
  syncFromManager: () => void;
}) {
  const openingPromisesRef = useRef<Map<string, InFlightBackendDocumentOpen>>(
    new Map(),
  );

  const openBackendDocumentShared = useCallback(
    (document: DocumentRead, token: number): Promise<void> => {
      const existingOpen = openingPromisesRef.current.get(document.id);
      if (existingOpen?.token === token) {
        return existingOpen.promise;
      }

      const openPromise = (async (): Promise<void> => {
        const docManager = docManagerRef.current;
        if (!runState.isRunTokenActive(token)) {
          return;
        }
        if (!docManager) {
          throw pdfViewerUnavailableError();
        }
        if (docManager.isDocumentOpen(document.id)) {
          syncFromManagerSafely(syncFromManager);
          return;
        }

        let buffer: ArrayBuffer;
        try {
          buffer = await getDocumentPdfBuffer(document.id, apiUrl);
          if (!runState.isRunTokenActive(token)) {
            return;
          }
        } catch (error) {
          if (!runState.isRunTokenActive(token)) {
            return;
          }
          logApiError("Failed to fetch PDF", error);
          const message = pdfOpenErrorMessage(error);
          throw pdfOpenFailedError(message);
        }

        try {
          await taskToPromise(
            docManager.openDocumentBuffer({
              buffer,
              name: document.title,
              documentId: document.id,
              autoActivate: false,
            }),
          );
        } catch (error) {
          if (!runState.isRunTokenActive(token)) {
            return;
          }
          logApiError("Failed to open PDF", error);
          const message = pdfOpenErrorMessage(error);
          throw pdfOpenFailedError(message);
        }

        if (!runState.isRunTokenActive(token)) {
          return;
        }
        syncFromManagerSafely(syncFromManager);
        if (!runState.isRunTokenActive(token)) {
          return;
        }
      })().finally(() => {
        const currentOpen = openingPromisesRef.current.get(document.id);
        if (
          currentOpen?.token === token &&
          currentOpen.promise === openPromise
        ) {
          openingPromisesRef.current.delete(document.id);
        }
      });

      openingPromisesRef.current.set(document.id, {
        promise: openPromise,
        token,
      });
      return openPromise;
    },
    [apiUrl, docManagerRef, runState, syncFromManager],
  );

  const openBackendDocument = useCallback(
    async (
      document: DocumentRead,
      options: OpenDocumentOptions = {},
    ): Promise<void> => {
      const token = runState.currentRunToken();
      const autoActivate = options.autoActivate ?? true;
      const docManager = docManagerRef.current;
      if (options.initialPageNumber) {
        restoreDocumentPage(document.id, options.initialPageNumber);
      }
      if (!runState.isRunTokenActive(token)) {
        return;
      }
      if (!docManager) {
        throw pdfViewerUnavailableError();
      }
      if (docManager.isDocumentOpen(document.id)) {
        if (autoActivate) {
          docManager.setActiveDocument(document.id);
        }
        syncFromManagerSafely(syncFromManager);
        return;
      }

      await openBackendDocumentShared(document, token);
      if (!runState.isRunTokenActive(token)) {
        return;
      }
      if (autoActivate) {
        const currentDocManager = docManagerRef.current;
        if (
          currentDocManager &&
          currentDocManager.isDocumentOpen(document.id)
        ) {
          currentDocManager.setActiveDocument(document.id);
          syncFromManagerSafely(syncFromManager);
        }
      }
    },
    [
      docManagerRef,
      openBackendDocumentShared,
      restoreDocumentPage,
      runState,
      syncFromManager,
    ],
  );

  const openDocument = useCallback(
    async (document: DocumentRead, options: OpenDocumentOptions = {}) => {
      try {
        await openBackendDocument(document, options);
      } catch (error) {
        const toastError = toastablePdfAdapterError(error);
        toast.error(toastError.title, {
          description: toastError.description,
        });
      }
    },
    [openBackendDocument],
  );

  return { openBackendDocument, openDocument };
}

export function useEmbedPdfAdapter(options: UseEmbedPdfAdapterOptions) {
  const runtime = useEmbedPdfAdapterRuntime();
  return useEmbedPdfAdapterForRuntime(runtime, options);
}

export function useEmbedPdfAdapterForRuntime(
  runtime: PdfAdapterRuntime,
  {
    apiUrl,
    handleAnnotationEvent,
    projectId,
    syncPendingSelection,
  }: UseEmbedPdfAdapterOptions,
) {
  const {
    adapterHasDocument,
    annotationAutosaveRef,
    annotationRef,
    bufferCacheRef,
    commitAdapterViewerState,
    currentPageByDocument,
    docManagerRef,
    exportRef,
    handleDocumentPageChange,
    isReady,
    openLocalPreviewDocument,
    removeClosedViewerDocument,
    resetViewerDocuments,
    restoreDocumentPage,
    restorePendingDocumentPage,
    runState,
    scrollRef,
    seedDocumentCurrentPage,
    setAdapterActiveDocument,
    setDocumentCurrentPage,
    setIsReady,
    upsertAdapterLoadSnapshot,
    currentPageByDocumentRef,
    viewerDocumentsRef,
    viewerRef,
    viewerState,
    viewerStateRef,
    viewportRef,
  } = runtime;

  const {
    clearSubscriptions,
    closeViewerDocument,
    onViewerReady,
    refreshViewerStateFromManager,
  } = useViewerRegistry({
    annotationAutosaveRef,
    annotationRef,
    docManagerRef,
    exportRef,
    handleAnnotationEvent,
    restorePendingDocumentPage,
    scrollRef,
    seedDocumentCurrentPage,
    handleDocumentPageChange,
    setIsReady,
    syncPendingSelection,
    removeClosedViewerDocument,
    commitAdapterViewerState,
    upsertAdapterLoadSnapshot,
    viewerDocumentsRef,
    viewportRef,
  });

  const { openBackendDocument, openDocument } = useBackendDocumentOpen({
    apiUrl,
    docManagerRef,
    restoreDocumentPage,
    runState,
    syncFromManager: refreshViewerStateFromManager,
  });

  const openLocalBuffer = useCallback(
    async ({
      file,
      fileName,
      openDocumentIds,
      tempId,
    }: LocalBufferOpenInput): Promise<string> => {
      const token = runState.currentRunToken();
      const docManager = docManagerRef.current;
      if (!docManager) {
        throw new Error("PDF viewer is still initializing.");
      }

      openLocalPreviewDocument({
        fileName,
        openDocumentIds,
        viewerDocumentId: tempId,
      });

      const cleanupPreviewArtifacts = async (closeManagerDocument: boolean) => {
        bufferCacheRef.current.delete(tempId);
        if (closeManagerDocument && docManager.isDocumentOpen(tempId)) {
          try {
            await taskToPromise(docManager.closeDocument(tempId));
          } catch {
            // Best-effort cleanup; visible preview state is still removed below.
          }
        }
        removeClosedViewerDocument(tempId);
      };

      try {
        const buffer = await file.arrayBuffer();
        if (!runState.isRunTokenActive(token) || !adapterHasDocument(tempId)) {
          await cleanupPreviewArtifacts(false);
          return tempId;
        }
        bufferCacheRef.current.set(tempId, buffer);
        await taskToPromise(
          docManager.openDocumentBuffer({
            autoActivate: true,
            buffer,
            documentId: tempId,
            name: fileName,
          }),
        );
        if (!runState.isRunTokenActive(token) || !adapterHasDocument(tempId)) {
          await cleanupPreviewArtifacts(true);
          return tempId;
        }
        syncFromManagerSafely(refreshViewerStateFromManager);
        return tempId;
      } catch (error) {
        if (!runState.isRunTokenActive(token) || !adapterHasDocument(tempId)) {
          await cleanupPreviewArtifacts(false);
          return tempId;
        }
        bufferCacheRef.current.delete(tempId);
        removeClosedViewerDocument(tempId);
        syncFromManagerSafely(refreshViewerStateFromManager);
        throw new Error(pdfOpenErrorMessage(error));
      }
    },
    [
      adapterHasDocument,
      bufferCacheRef,
      docManagerRef,
      openLocalPreviewDocument,
      removeClosedViewerDocument,
      runState,
      refreshViewerStateFromManager,
    ],
  );

  const { activateDocument, closeDocument, isDocumentOpen } =
    useViewerDocumentControls({
      bufferCacheRef,
      closeViewerDocument,
      docManagerRef,
      refreshViewerStateFromManager,
      setAdapterActiveDocument,
      viewerStateRef,
    });

  const resetAdapterState = useCallback(() => {
    clearSubscriptions();
    docManagerRef.current = null;
    annotationAutosaveRef.current = null;
    exportRef.current = null;
    scrollRef.current = null;
    viewportRef.current = null;
    setIsReady(false);
    annotationRef.current = null;
    bufferCacheRef.current.clear();
    resetViewerDocuments();
  }, [
    annotationAutosaveRef,
    annotationRef,
    bufferCacheRef,
    clearSubscriptions,
    docManagerRef,
    exportRef,
    resetViewerDocuments,
    scrollRef,
    setIsReady,
    viewportRef,
  ]);

  useEffect(() => {
    runState.invalidate();
    resetAdapterState();
  }, [apiUrl, projectId, resetAdapterState, runState]);

  useEffect(
    () => () => {
      clearSubscriptions();
    },
    [clearSubscriptions],
  );

  const adapterState = useMemo<PdfAdapterState>(
    () => ({
      activeViewerDocumentId: viewerState.activeDocumentId,
      isReady,
      openDocuments: viewerState.documents,
      openViewerDocumentIds: viewerState.openDocumentIds,
      pageByViewerDocumentId: currentPageByDocument,
    }),
    [currentPageByDocument, isReady, viewerState],
  );

  const adapterActions = useMemo<PdfAdapterActions>(
    () => ({
      activateDocument,
      closeDocument,
      isDocumentOpen,
      openBackendDocument,
      openDocument,
      openLocalBuffer,
    }),
    [
      activateDocument,
      closeDocument,
      isDocumentOpen,
      openBackendDocument,
      openDocument,
      openLocalBuffer,
    ],
  );

  const getViewerState = useCallback(() => viewerStateRef.current, [
    viewerStateRef,
  ]);
  const getViewerDocuments = useCallback(
    () => viewerDocumentsRef.current,
    [viewerDocumentsRef],
  );
  const getCurrentPageByDocument = useCallback(
    () => currentPageByDocumentRef.current,
    [currentPageByDocumentRef],
  );
  const geometry = useViewerDocumentGeometry({ scrollRef, viewportRef });

  const annotationAutosavePort =
    useMemo<AnnotationAutosaveAdapterPort>(
      () => ({
        getAutosaveHandle: () => {
          const capabilities = annotationAutosaveRef.current;
          if (!capabilities) {
            return null;
          }
          return {
            commitAnnotations: async (viewerDocumentId) => {
              const annotationScope =
                capabilities.annotation.forDocument(viewerDocumentId);
              if (annotationScope.commit) {
                await taskToPromise(annotationScope.commit());
              }
            },
            exportAnnotatedPdf: async (viewerDocumentId) => {
              const exportScope =
                capabilities.exportApi.forDocument?.(viewerDocumentId) ??
                capabilities.exportApi;
              return taskToPromise(exportScope.saveAsCopy());
            },
          };
        },
      }),
      [annotationAutosaveRef],
    );

  const transientAnnotationPort = useMemo<TransientAnnotationAdapterPort>(
    () => ({
      createAnnotation: (viewerDocumentId, pageIndex, annotation) => {
        annotationRef.current
          ?.forDocument(viewerDocumentId)
          .createAnnotation(pageIndex, annotation);
      },
      purgeAnnotation: (viewerDocumentId, pageIndex, annotationId) => {
        const annotation = annotationRef.current;
        if (!annotation) {
          return;
        }
        const scope = annotation.forDocument(viewerDocumentId);
        if (scope.purgeAnnotation) {
          scope.purgeAnnotation(pageIndex, annotationId);
        } else {
          annotation.purgeAnnotation?.(pageIndex, annotationId, viewerDocumentId);
        }
      },
    }),
    [annotationRef],
  );

  const citationHighlightPort = useMemo<CitationHighlightAdapterPort>(
    () => ({
      activateViewerDocument: (viewerDocumentId) => {
        const docManager = docManagerRef.current;
        if (!docManager || !docManager.isDocumentOpen(viewerDocumentId)) {
          return false;
        }
        docManager.setActiveDocument(viewerDocumentId);
        setAdapterActiveDocument(viewerDocumentId);
        syncFromManagerSafely(refreshViewerStateFromManager);
        return true;
      },
      createAnnotation: (viewerDocumentId, pageIndex, annotation) => {
        const annotationCapability = annotationRef.current;
        if (!annotationCapability) {
          return false;
        }
        annotationCapability
          .forDocument(viewerDocumentId)
          .createAnnotation(pageIndex, annotation);
        return true;
      },
      isViewerDocumentAvailable: (viewerDocumentId) => {
        const docManager = docManagerRef.current;
        return Boolean(
          docManager && docManager.isDocumentOpen(viewerDocumentId),
        );
      },
      scrollToPage: (
        viewerDocumentId: string,
        pageIndex: number,
        options?: ScrollPageTargetOptions,
      ) => {
        if (!Number.isInteger(pageIndex) || pageIndex < 0) {
          return;
        }
        const scroll = scrollRef.current;
        if (!scroll) {
          return;
        }
        const scope = scroll.forDocument?.(viewerDocumentId) ?? scroll;
        scope.scrollToPage({
          pageNumber: pageIndex + 1,
          pageCoordinates: options?.pageCoordinates,
          behavior: "smooth",
          alignX: options?.alignX ?? 50,
          alignY: options?.alignY ?? 50,
        });
      },
    }),
    [
      annotationRef,
      docManagerRef,
      scrollRef,
      setAdapterActiveDocument,
      refreshViewerStateFromManager,
    ],
  );

  useEffect(() => {
    if (process.env.NEXT_PUBLIC_E2E !== "1") return;

    const testWindow = window as typeof window & {
      __mathReaderReportDocumentPage?: (
        documentId: string,
        pageNumber: number,
      ) => void;
    };
    testWindow.__mathReaderReportDocumentPage = handleDocumentPageChange;

    return () => {
      delete testWindow.__mathReaderReportDocumentPage;
    };
  }, [handleDocumentPageChange]);

  return {
    annotationAutosavePort,
    actions: adapterActions,
    citationHighlightPort,
    geometry,
    onViewerReady: onViewerReady as (registry: PluginRegistry) => void,
    selectors: {
      getCurrentPageByDocument,
      getViewerDocuments,
      getViewerState,
    },
    state: adapterState,
    transientAnnotationPort,
    viewerRef,
    setDocumentCurrentPage,
  };
}
