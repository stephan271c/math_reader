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

import {
  getDocumentPdfBuffer,
  type ProjectDocumentSummaryRead,
} from "@/lib/api/backend";
import { logApiError } from "@/lib/frontend-logger";
import type {
  OpenDocumentOptions,
  ScrollPageTargetOptions,
} from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import {
  pdfHydrationTimedOutError,
  pdfOpenFailedError,
  pdfViewerUnavailableError,
  type PdfHydrationTimeoutOperation,
  toastablePdfAdapterError,
} from "./pdf-adapter-errors";
import { pdfOpenErrorMessage, syncFromManagerSafely } from "./pdf-open-helpers";
import {
  createEmbedPdfAnnotationAutosaveHandle,
  type SourceAnnotationBaselines,
} from "./embedpdf-annotation-persistence";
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
  createAbortController: (token: number) => AbortController;
  currentRunToken: () => number;
  invalidate: () => void;
  isRunTokenActive: (token: number) => boolean;
  releaseAbortController: (token: number, controller: AbortController) => void;
};

type InFlightBackendDocumentOpen = {
  promise: Promise<void>;
  token: number;
};

type EnsureViewerReady = (
  token: number,
) => Promise<DocumentManagerCapability | null>;

export type PdfHydrationDeadlineScheduler = Readonly<{
  schedule: (callback: () => void, delayMs: number) => () => void;
}>;

export const PDF_WORKSPACE_HYDRATION_TIMEOUT_MS = 120_000;

const browserHydrationDeadlineScheduler: PdfHydrationDeadlineScheduler = {
  schedule: (callback, delayMs) => {
    const handle = globalThis.setTimeout(callback, delayMs);
    return () => globalThis.clearTimeout(handle);
  },
};

type PdfHydrationDeadline = Readonly<{
  scheduler: PdfHydrationDeadlineScheduler;
  timeoutMs: number;
}>;

interface UseEmbedPdfAdapterOptions {
  apiUrl: string;
  handleAnnotationEvent: (
    event: PdfAnnotationEvent,
    fallbackDocumentId?: string | null,
  ) => void;
  handleSelectionEvent: (event: PdfSelectionEvent) => void;
  hydrationDeadline?: Partial<PdfHydrationDeadline>;
  projectId: string;
}

class ObsoletePdfHydrationAttemptError extends Error {
  constructor() {
    super("PDF workspace hydration attempt was replaced.");
    this.name = "ObsoletePdfHydrationAttemptError";
  }
}

function useBackendDocumentOpen({
  apiUrl,
  docManagerRef,
  ensureViewerReady,
  openingPromisesRef,
  restoreDocumentPage,
  runState,
  seedDocumentPageRestore,
  syncFromManager,
  hydrationDeadline,
  obsoleteHydrationRun,
}: {
  apiUrl: string;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  ensureViewerReady: EnsureViewerReady;
  openingPromisesRef: RefObject<Map<string, InFlightBackendDocumentOpen>>;
  restoreDocumentPage: (
    documentId: string,
    pageNumber: number,
  ) => Promise<void>;
  runState: AdapterRunState;
  seedDocumentPageRestore: (documentId: string, pageNumber: number) => void;
  syncFromManager: () => void;
  hydrationDeadline: PdfHydrationDeadline;
  obsoleteHydrationRun: (token: number) => void;
}) {
  const openBackendDocumentShared = useCallback(
    (
      document: ProjectDocumentSummaryRead,
      token: number,
      signal?: AbortSignal,
      onPhase?: (phase: PdfHydrationTimeoutOperation) => void,
    ): Promise<void> => {
      const existingOpen = openingPromisesRef.current.get(document.id);
      if (existingOpen?.token === token) {
        onPhase?.("viewer-open");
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
          onPhase?.("pdf-request");
          buffer = await getDocumentPdfBuffer(document.id, apiUrl, { signal });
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
          onPhase?.("viewer-open");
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
    [apiUrl, docManagerRef, openingPromisesRef, runState, syncFromManager],
  );

  const openBackendDocumentForRun = useCallback(
    async (
      document: ProjectDocumentSummaryRead,
      options: OpenDocumentOptions,
      token: number,
      signal?: AbortSignal,
      onPhase?: (phase: PdfHydrationTimeoutOperation) => void,
    ): Promise<void> => {
      onPhase?.("viewer-startup");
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
          onPhase?.("page-restore");
          await restoreDocumentPage(document.id, initialPageNumber);
        }
        return;
      }

      await openBackendDocumentShared(document, token, signal, onPhase);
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
        onPhase?.("page-restore");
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

  const openBackendDocument = useCallback(
    (
      document: ProjectDocumentSummaryRead,
      options: OpenDocumentOptions = {},
    ): Promise<void> =>
      openBackendDocumentForRun(document, options, runState.currentRunToken()),
    [openBackendDocumentForRun, runState],
  );

  const openBackendDocumentForHydration = useCallback(
    (
      document: ProjectDocumentSummaryRead,
      options: OpenDocumentOptions = {},
      externalSignal?: AbortSignal,
    ): Promise<void> => {
      const token = runState.currentRunToken();
      const abortController = runState.createAbortController(token);
      if (externalSignal?.aborted) {
        obsoleteHydrationRun(token);
        return Promise.reject(new ObsoletePdfHydrationAttemptError());
      }
      let phase: PdfHydrationTimeoutOperation = "viewer-startup";
      const operation = openBackendDocumentForRun(
        document,
        options,
        token,
        abortController.signal,
        (nextPhase) => {
          phase = nextPhase;
        },
      );

      return new Promise<void>((resolve, reject) => {
        let settled = false;
        let cancelDeadline = () => {};
        const cleanup = () => {
          cancelDeadline();
          abortController.signal.removeEventListener("abort", handleAbort);
          externalSignal?.removeEventListener("abort", handleExternalAbort);
          runState.releaseAbortController(token, abortController);
        };
        const settle = (complete: () => void) => {
          if (settled) return;
          settled = true;
          cleanup();
          complete();
        };
        const handleAbort = () => {
          settle(() => reject(new ObsoletePdfHydrationAttemptError()));
        };
        const handleExternalAbort = () => {
          if (settled) return;
          obsoleteHydrationRun(token);
          settle(() => reject(new ObsoletePdfHydrationAttemptError()));
        };
        abortController.signal.addEventListener("abort", handleAbort, {
          once: true,
        });
        externalSignal?.addEventListener("abort", handleExternalAbort, {
          once: true,
        });
        cancelDeadline = hydrationDeadline.scheduler.schedule(() => {
          if (settled) return;
          const timeoutError = pdfHydrationTimedOutError(phase);
          settled = true;
          cancelDeadline();
          abortController.signal.removeEventListener("abort", handleAbort);
          externalSignal?.removeEventListener("abort", handleExternalAbort);
          obsoleteHydrationRun(token);
          reject(timeoutError);
        }, hydrationDeadline.timeoutMs);
        void operation.then(
          () => settle(resolve),
          (error) => settle(() => reject(error)),
        );
      });
    },
    [
      hydrationDeadline,
      obsoleteHydrationRun,
      openBackendDocumentForRun,
      runState,
    ],
  );

  const openDocument = useCallback(
    async (
      document: ProjectDocumentSummaryRead,
      options: OpenDocumentOptions = {},
    ) => {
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

  return {
    openBackendDocument,
    openBackendDocumentForHydration,
    openDocument,
  };
}

export function useEmbedPdfAdapter({
  apiUrl,
  handleAnnotationEvent,
  handleSelectionEvent,
  hydrationDeadline: hydrationDeadlineOptions,
  projectId,
}: UseEmbedPdfAdapterOptions) {
  const docManagerRef = useRef<DocumentManagerCapability | null>(null);
  const annotationRef = useRef<AnnotationCapability | null>(null);
  const annotationAutosaveRef = useRef<AnnotationAutosaveCapabilities | null>(
    null,
  );
  const sourceAnnotationsRef = useRef(new Map() as SourceAnnotationBaselines);
  const annotationFlushHandlerRef = useRef<
    ((viewerDocumentId: string) => Promise<void>) | null
  >(null);
  const scrollRef = useRef<ScrollCapability | null>(null);
  const viewportRef = useRef<ViewportCapability | null>(null);
  const exportRef = useRef<ExportCapability | null>(null);
  const selectionRef = useRef<EmbedPdfSelectionCapability | null>(null);
  const runTokenRef = useRef(0);
  const runAbortControllersRef = useRef(
    new Map<number, Set<AbortController>>(),
  );
  const openingPromisesRef = useRef<Map<string, InFlightBackendDocumentOpen>>(
    new Map(),
  );
  const bufferCacheRef = useRef<Map<string, ArrayBuffer>>(new Map());
  const [viewerStore] = useState(createPdfViewerRuntimeStore);
  const [annotationCapabilityRevision, setAnnotationCapabilityRevision] =
    useState(0);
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
  const flushAnnotationsBeforeClose = useCallback(
    (viewerDocumentId: string) =>
      annotationFlushHandlerRef.current?.(viewerDocumentId) ??
      Promise.resolve(),
    [],
  );
  const handleAnnotationReady = useCallback(
    () => setAnnotationCapabilityRevision((revision) => revision + 1),
    [],
  );

  const runState = useMemo<AdapterRunState>(
    () => ({
      createAbortController: (token) => {
        const controller = new AbortController();
        const existing = runAbortControllersRef.current.get(token);
        if (existing) {
          existing.add(controller);
        } else {
          runAbortControllersRef.current.set(token, new Set([controller]));
        }
        return controller;
      },
      currentRunToken: () => runTokenRef.current,
      invalidate: () => {
        runAbortControllersRef.current.forEach((controllers) => {
          controllers.forEach((controller) => controller.abort());
        });
        runAbortControllersRef.current.clear();
        runTokenRef.current += 1;
      },
      isRunTokenActive: (token: number) => runTokenRef.current === token,
      releaseAbortController: (token, controller) => {
        const controllers = runAbortControllersRef.current.get(token);
        controllers?.delete(controller);
        if (controllers?.size === 0) {
          runAbortControllersRef.current.delete(token);
        }
      },
    }),
    [],
  );
  const hydrationDeadline = useMemo<PdfHydrationDeadline>(
    () => ({
      scheduler:
        hydrationDeadlineOptions?.scheduler ??
        browserHydrationDeadlineScheduler,
      timeoutMs:
        hydrationDeadlineOptions?.timeoutMs ??
        PDF_WORKSPACE_HYDRATION_TIMEOUT_MS,
    }),
    [hydrationDeadlineOptions?.scheduler, hydrationDeadlineOptions?.timeoutMs],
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
    flushAnnotationsBeforeClose,
    handleAnnotationEvent,
    handleAnnotationReady,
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
    sourceAnnotationsRef.current.clear();
    bufferCacheRef.current.clear();
    openingPromisesRef.current.clear();
    resetViewerDocuments();
  }, [clearSubscriptions, resetViewerDocuments, resetViewerStartup]);
  const obsoleteAdapterRun = useCallback(
    (expectedToken?: number) => {
      if (
        expectedToken !== undefined &&
        !runState.isRunTokenActive(expectedToken)
      ) {
        return;
      }
      runState.invalidate();
      resetAdapterState();
    },
    [resetAdapterState, runState],
  );

  const { openBackendDocument, openBackendDocumentForHydration, openDocument } =
    useBackendDocumentOpen({
      apiUrl,
      docManagerRef,
      ensureViewerReady,
      hydrationDeadline,
      obsoleteHydrationRun: obsoleteAdapterRun,
      openingPromisesRef,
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

  useLayoutEffect(() => {
    // This reset must finish before descendant hydration passive effects run.
    obsoleteAdapterRun();
  }, [apiUrl, obsoleteAdapterRun, projectId]);

  useEffect(() => () => obsoleteAdapterRun(), [obsoleteAdapterRun]);

  const adapterActions = useMemo<PdfAdapterActions>(
    () => ({
      activateDocument,
      closeDocument,
      isDocumentOpen,
      openBackendDocument,
      openBackendDocumentForHydration,
      openDocument,
      openLocalBuffer,
    }),
    [
      activateDocument,
      closeDocument,
      isDocumentOpen,
      openBackendDocument,
      openBackendDocumentForHydration,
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
        return createEmbedPdfAnnotationAutosaveHandle(
          capabilities.annotation,
          sourceAnnotationsRef.current,
        );
      },
      registerFlushHandler: (handler) => {
        annotationFlushHandlerRef.current = handler;
        return () => {
          if (annotationFlushHandlerRef.current === handler) {
            annotationFlushHandlerRef.current = null;
          }
        };
      },
    }),
    [annotationAutosaveRef, sourceAnnotationsRef],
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

  return {
    annotationCapabilityRevision,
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
