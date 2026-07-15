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
import type { PDFViewerRef } from "@embedpdf/react-pdf-viewer";
import { toast } from "sonner";

import { getDocumentPdfBuffer, type DocumentRead } from "@/lib/api/backend";
import { logApiError } from "@/lib/frontend-logger";
import { useLatestRef } from "@/hooks/use-latest-ref";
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
  type ExportCapability,
  type PluginRegistry,
} from "./embedpdf-capabilities";
import type { EmbedPdfViewerMountControls } from "./embedpdf-viewer-mount-context";
import { useViewerDocumentControls } from "./use-viewer-document-controls";
import { useViewerDocumentGeometry } from "./use-viewer-document-geometry";
import { useViewerDocuments } from "./use-viewer-documents";
import { useViewerRegistry } from "./use-viewer-registry";
import type {
  AnnotationAutosaveAdapterPort,
  CitationHighlightAdapterPort,
  LocalBufferOpenInput,
  PdfAdapterActions,
  PdfAnnotationEvent,
  PdfAdapterState,
  PdfSelectionChange,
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

type PendingViewerReady = Readonly<{
  promise: Promise<DocumentManagerCapability | null>;
  reject: (error: unknown) => void;
  resolve: (docManager: DocumentManagerCapability | null) => void;
  scopeKey: string;
  token: number;
}>;

type ViewerRequest = Readonly<{
  scopeKey: string;
  token: number;
}>;

interface UseEmbedPdfAdapterOptions {
  apiUrl: string;
  handleAnnotationEvent: (
    event: PdfAnnotationEvent,
    fallbackDocumentId?: string | null,
  ) => void;
  projectId: string;
  syncPendingSelection: (change: PdfSelectionChange) => Promise<void>;
}

function useBackendDocumentOpen({
  apiUrl,
  docManagerRef,
  ensureViewerReady,
  restoreDocumentPage,
  runState,
  syncFromManager,
}: {
  apiUrl: string;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  ensureViewerReady: EnsureViewerReady;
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
      const docManager = await ensureViewerReady(token);
      if (!docManager || !runState.isRunTokenActive(token)) {
        return;
      }
      const autoActivate = options.autoActivate ?? true;
      if (options.initialPageNumber) {
        restoreDocumentPage(document.id, options.initialPageNumber);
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
      ensureViewerReady,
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

export function useEmbedPdfAdapter({
  apiUrl,
  handleAnnotationEvent,
  projectId,
  syncPendingSelection,
}: UseEmbedPdfAdapterOptions) {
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
  const [viewerStore] = useState(createPdfViewerRuntimeStore);
  const viewerSnapshot = useSyncExternalStore(
    viewerStore.subscribe,
    viewerStore.getSnapshot,
    getPdfViewerRuntimeServerSnapshot,
  );
  const viewerScopeKey = useMemo(
    () => JSON.stringify([apiUrl, projectId]),
    [apiUrl, projectId],
  );
  const viewerScopeKeyRef = useLatestRef(viewerScopeKey);
  const [viewerRequest, setViewerRequest] = useState<ViewerRequest | null>(
    null,
  );
  const pendingViewerReadyRef = useRef<PendingViewerReady | null>(null);
  const readyViewerScopeKeyRef = useRef<string | null>(null);

  const {
    adapterHasDocument,
    handleDocumentPageChange,
    openLocalPreviewDocument,
    removeClosedViewerDocument,
    resetViewerDocuments,
    restoreDocumentPage,
    restorePendingDocumentPage,
    seedDocumentCurrentPage,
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

  const ensureViewerReady = useCallback<EnsureViewerReady>(
    (token) => {
      if (!runState.isRunTokenActive(token)) {
        return Promise.resolve(null);
      }
      const scopeKey = viewerScopeKeyRef.current;
      if (
        readyViewerScopeKeyRef.current === scopeKey &&
        docManagerRef.current
      ) {
        return Promise.resolve(docManagerRef.current);
      }

      const pending = pendingViewerReadyRef.current;
      if (pending?.token === token && pending.scopeKey === scopeKey) {
        return pending.promise;
      }

      let resolve!: PendingViewerReady["resolve"];
      let reject!: PendingViewerReady["reject"];
      const promise = new Promise<DocumentManagerCapability | null>(
        (resolvePromise, rejectPromise) => {
          resolve = resolvePromise;
          reject = rejectPromise;
        },
      );
      pendingViewerReadyRef.current = {
        promise,
        reject,
        resolve,
        scopeKey,
        token,
      };
      setViewerRequest({ scopeKey, token });
      return promise;
    },
    [docManagerRef, runState, viewerScopeKeyRef],
  );

  const cancelPendingViewerReady = useCallback(() => {
    const pending = pendingViewerReadyRef.current;
    pendingViewerReadyRef.current = null;
    pending?.resolve(null);
  }, []);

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
    restorePendingDocumentPage,
    scrollRef,
    seedDocumentCurrentPage,
    handleDocumentPageChange,
    setIsReady,
    syncPendingSelection,
    removeClosedViewerDocument,
    getViewerState,
    syncAdapterManagerSnapshot,
    upsertAdapterLoadSnapshot,
    viewportRef,
  });

  const handleViewerReady = useCallback(
    (registry: PluginRegistry, requestToken: number | null) => {
      const pending = pendingViewerReadyRef.current;
      if (
        !pending ||
        pending.token !== requestToken ||
        pending.scopeKey !== viewerScopeKey ||
        !runState.isRunTokenActive(pending.token)
      ) {
        return;
      }

      initializeViewerRegistry(registry);
      const docManager = docManagerRef.current;
      pendingViewerReadyRef.current = null;
      if (docManager) {
        readyViewerScopeKeyRef.current = viewerScopeKey;
        pending.resolve(docManager);
      } else {
        readyViewerScopeKeyRef.current = null;
        pending.reject(pdfViewerUnavailableError());
      }
    },
    [docManagerRef, initializeViewerRegistry, runState, viewerScopeKey],
  );

  const { openBackendDocument, openDocument } = useBackendDocumentOpen({
    apiUrl,
    docManagerRef,
    ensureViewerReady,
    restoreDocumentPage,
    runState,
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
      getViewerState,
      refreshViewerStateFromManager,
      setAdapterActiveDocument,
    });

  const resetAdapterState = useCallback(() => {
    cancelPendingViewerReady();
    setViewerRequest(null);
    clearSubscriptions();
    docManagerRef.current = null;
    readyViewerScopeKeyRef.current = null;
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
    cancelPendingViewerReady,
    clearSubscriptions,
    docManagerRef,
    exportRef,
    resetViewerDocuments,
    scrollRef,
    setIsReady,
    viewportRef,
  ]);

  useLayoutEffect(() => {
    runState.invalidate();
    // This reset must finish before descendant hydration passive effects run.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    resetAdapterState();
  }, [apiUrl, projectId, resetAdapterState, runState]);

  useEffect(
    () => () => {
      cancelPendingViewerReady();
      clearSubscriptions();
    },
    [cancelPendingViewerReady, clearSubscriptions],
  );

  const adapterState = useMemo<PdfAdapterState>(
    () => ({
      activeViewerDocumentId: viewerSnapshot.viewerState.activeDocumentId,
      isReady,
      openDocuments: viewerSnapshot.viewerState.documents,
      openViewerDocumentIds: viewerSnapshot.viewerState.openDocumentIds,
      pageByViewerDocumentId: viewerSnapshot.currentPageByDocument,
    }),
    [isReady, viewerSnapshot],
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
    viewerRef,
    viewportRef,
  });
  const viewerRequestToken =
    viewerRequest?.scopeKey === viewerScopeKey ? viewerRequest.token : null;
  const viewerMountEnabled = viewerRequestToken !== null;
  const viewerMount = useMemo<EmbedPdfViewerMountControls>(
    () => ({
      enabled: viewerMountEnabled,
      onViewerReady: (registry) =>
        handleViewerReady(registry, viewerRequestToken),
      viewerRef,
    }),
    [handleViewerReady, viewerMountEnabled, viewerRef, viewerRequestToken],
  );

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
    selectors: {
      getCurrentPageByDocument,
      getViewerSnapshot,
      getViewerState,
    },
    state: adapterState,
    transientAnnotationPort,
    viewerMount,
  };
}
