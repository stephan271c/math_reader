import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type RefObject,
} from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";
import { toast } from "sonner";

import { getDocumentPdfBuffer, type DocumentRead } from "@/lib/api/backend";
import { logApiError } from "@/lib/frontend-logger";
import type {
  OpenDocumentOptions,
  ScrollPageTargetOptions,
} from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import {
  pdfOpenFailedError,
  pdfViewerUnavailableError,
  toastablePdfAdapterError,
} from "./pdf-adapter-errors";
import { pdfOpenErrorMessage, syncFromManagerSafely } from "./pdf-open-helpers";
import {
  createPdfViewerRuntimeStore,
  getPdfViewerRuntimeServerSnapshot,
} from "./pdf-viewer-runtime-store";
import {
  taskToPromise,
  type AnnotationAutosaveCapabilities,
  type AnnotationCapability,
  type DocumentManagerCapability,
  type EmbedPdfSelectionCapability,
  type ExportCapability,
} from "./embedpdf-capabilities";
import { useViewerDocumentControls } from "./use-viewer-document-controls";
import { useViewerDocumentGeometry } from "./use-viewer-document-geometry";
import { useViewerDocuments } from "./use-viewer-documents";
import { useEmbedPdfViewerStartup } from "./use-embedpdf-viewer-startup";
import { useViewerRegistry } from "./use-viewer-registry";
import type {
  AnnotationAutosaveAdapterPort,
  CitationHighlightAdapterPort,
  LocalBufferOpenInput,
  PdfAdapterActions,
  PdfAnnotationEvent,
  PdfSelectionAdapterPort,
  PdfSelectionEvent,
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

type EnsureViewerReady = (
  token: number,
) => Promise<DocumentManagerCapability | null>;

interface UseEmbedPdfAdapterOptions {
  apiUrl: string;
  handleAnnotationEvent: (
    event: PdfAnnotationEvent,
    fallbackDocumentId?: string | null,
  ) => void;
  handleSelectionEvent: (event: PdfSelectionEvent) => void;
  projectId: string;
}

function useBackendDocumentOpen({
  apiUrl,
  docManagerRef,
  ensureViewerReady,
  restoreDocumentPage,
  runState,
  seedDocumentPageRestore,
  syncFromManager,
}: {
  apiUrl: string;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  ensureViewerReady: EnsureViewerReady;
  restoreDocumentPage: (
    documentId: string,
    pageNumber: number,
  ) => Promise<void>;
  runState: AdapterRunState;
  seedDocumentPageRestore: (documentId: string, pageNumber: number) => void;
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
      const docManager = await ensureViewerReady(token);
      if (!docManager || !runState.isRunTokenActive(token)) {
        return;
      }
      const autoActivate = options.autoActivate ?? true;
      const initialPageNumber = options.initialPageNumber;
      if (initialPageNumber) {
        seedDocumentPageRestore(document.id, initialPageNumber);
      }
      if (docManager.isDocumentOpen(document.id)) {
        if (autoActivate) {
          docManager.setActiveDocument(document.id);
        }
        syncFromManagerSafely(syncFromManager);
        if (
          initialPageNumber &&
          (autoActivate || docManager.getActiveDocumentId() === document.id)
        ) {
          await restoreDocumentPage(document.id, initialPageNumber);
        }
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
      if (initialPageNumber && autoActivate) {
        await restoreDocumentPage(document.id, initialPageNumber);
      }
    },
    [
      docManagerRef,
      ensureViewerReady,
      openBackendDocumentShared,
      restoreDocumentPage,
      runState,
      seedDocumentPageRestore,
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

export function useEmbedPdfAdapter({
  apiUrl,
  handleAnnotationEvent,
  handleSelectionEvent,
  projectId,
}: UseEmbedPdfAdapterOptions) {
  const docManagerRef = useRef<DocumentManagerCapability | null>(null);
  const annotationRef = useRef<AnnotationCapability | null>(null);
  const annotationAutosaveRef = useRef<AnnotationAutosaveCapabilities | null>(
    null,
  );
  const scrollRef = useRef<ScrollCapability | null>(null);
  const viewportRef = useRef<ViewportCapability | null>(null);
  const exportRef = useRef<ExportCapability | null>(null);
  const selectionRef = useRef<EmbedPdfSelectionCapability | null>(null);
  const runTokenRef = useRef(0);
  const bufferCacheRef = useRef<Map<string, ArrayBuffer>>(new Map());
  const [viewerStore] = useState(createPdfViewerRuntimeStore);
  const viewerSnapshot = useSyncExternalStore(
    viewerStore.subscribe,
    viewerStore.getSnapshot,
    getPdfViewerRuntimeServerSnapshot,
  );

  const {
    adapterHasDocument,
    handleDocumentLayoutReady,
    handleDocumentOpened,
    handleDocumentPageChange,
    openLocalPreviewDocument,
    removeClosedViewerDocument,
    resetViewerDocuments,
    restoreDocumentPage,
    seedDocumentCurrentPage,
    seedDocumentPageRestore,
    setAdapterActiveDocument,
    syncAdapterManagerSnapshot,
    upsertAdapterLoadSnapshot,
  } = useViewerDocuments({ scrollRef, store: viewerStore });

  const getViewerState = useCallback(
    () => viewerStore.getSnapshot().viewerState,
    [viewerStore],
  );
  const getViewerSnapshot = useCallback(
    () => viewerStore.getSnapshot(),
    [viewerStore],
  );
  const getCurrentPageByDocument = useCallback(
    () => viewerStore.getSnapshot().currentPageByDocument,
    [viewerStore],
  );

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

  const {
    clearSubscriptions,
    closeViewerDocument,
    onViewerReady: initializeViewerRegistry,
    refreshViewerStateFromManager,
  } = useViewerRegistry({
    annotationAutosaveRef,
    annotationRef,
    docManagerRef,
    exportRef,
    handleAnnotationEvent,
    handleSelectionEvent,
    handleDocumentLayoutReady,
    handleDocumentOpened,
    scrollRef,
    seedDocumentCurrentPage,
    handleDocumentPageChange,
    selectionRef,
    removeClosedViewerDocument,
    getViewerState,
    syncAdapterManagerSnapshot,
    upsertAdapterLoadSnapshot,
    viewportRef,
  });

  const { ensureViewerReady, resetViewerStartup, viewerMount } =
    useEmbedPdfViewerStartup({
      apiUrl,
      docManagerRef,
      initializeViewerRegistry,
      isRunTokenActive: runState.isRunTokenActive,
      projectId,
    });

  const { openBackendDocument, openDocument } = useBackendDocumentOpen({
    apiUrl,
    docManagerRef,
    ensureViewerReady,
    restoreDocumentPage,
    runState,
    seedDocumentPageRestore,
    syncFromManager: refreshViewerStateFromManager,
  });

  const openLocalBuffer = useCallback(
    async ({
      file,
      fileName,
      tempId,
    }: LocalBufferOpenInput): Promise<string> => {
      const token = runState.currentRunToken();
      const docManager = await ensureViewerReady(token);
      if (!docManager || !runState.isRunTokenActive(token)) {
        return tempId;
      }

      openLocalPreviewDocument({
        fileName,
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
      ensureViewerReady,
      openLocalPreviewDocument,
      removeClosedViewerDocument,
      refreshViewerStateFromManager,
      runState,
    ],
  );

  const { activateDocument, closeDocument, isDocumentOpen } =
    useViewerDocumentControls({
      bufferCacheRef,
      closeViewerDocument,
      docManagerRef,
      getCurrentPageByDocument,
      getViewerState,
      refreshViewerStateFromManager,
      restoreDocumentPage,
      setAdapterActiveDocument,
    });

  const resetAdapterState = useCallback(() => {
    resetViewerStartup();
    clearSubscriptions();
    docManagerRef.current = null;
    annotationAutosaveRef.current = null;
    exportRef.current = null;
    selectionRef.current = null;
    scrollRef.current = null;
    viewportRef.current = null;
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
    resetViewerStartup,
    scrollRef,
    selectionRef,
    viewportRef,
  ]);

  useLayoutEffect(() => {
    runState.invalidate();
    // This reset must finish before descendant hydration passive effects run.
    resetAdapterState();
  }, [apiUrl, projectId, resetAdapterState, runState]);

  useEffect(
    () => () => {
      clearSubscriptions();
    },
    [clearSubscriptions],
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

  const geometry = useViewerDocumentGeometry({
    scrollRef,
    viewerRef: viewerMount.viewerRef,
    viewportRef,
  });

  const annotationAutosavePort = useMemo<AnnotationAutosaveAdapterPort>(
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
        const annotationCapability = annotationRef.current;
        if (!annotationCapability) {
          return false;
        }
        annotationCapability
          .forDocument(viewerDocumentId)
          .createAnnotation(pageIndex, annotation);
        return true;
      },
      purgeAnnotation: (viewerDocumentId, pageIndex, annotationId) => {
        const annotation = annotationRef.current;
        if (!annotation) {
          return false;
        }
        const scope = annotation.forDocument(viewerDocumentId);
        if (scope.purgeAnnotation) {
          scope.purgeAnnotation(pageIndex, annotationId);
          return true;
        }
        if (scope.deleteAnnotation) {
          scope.deleteAnnotation(pageIndex, annotationId);
          return true;
        }
        if (annotation.purgeAnnotation) {
          annotation.purgeAnnotation(pageIndex, annotationId, viewerDocumentId);
          return true;
        }
        return false;
      },
    }),
    [annotationRef],
  );

  const selectionPort = useMemo<PdfSelectionAdapterPort>(
    () => ({
      clearNativeSelection: (viewerDocumentId) => {
        const selection = selectionRef.current;
        if (!selection) {
          return false;
        }
        try {
          selection.forDocument(viewerDocumentId).clear();
          return true;
        } catch {
          return false;
        }
      },
    }),
    [selectionRef],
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
    snapshot: viewerSnapshot,
    selectors: {
      getCurrentPageByDocument,
      getViewerSnapshot,
      getViewerState,
    },
    selectionPort,
    transientAnnotationPort,
    viewerMount,
  };
}
