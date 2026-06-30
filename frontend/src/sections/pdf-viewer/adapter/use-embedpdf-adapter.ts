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
  type BackendDocumentOpenOperation,
  pdfOpenFailedError,
  pdfViewerUnavailableError,
  toastablePdfAdapterError,
} from "@/providers/pdf-viewer/backend-document-open";
import {
  pdfOpenErrorMessage,
  syncFromManagerSafely,
} from "@/providers/pdf-viewer/document-open-action-helpers";
import {
  taskToPromise,
  type AnnotationAutosaveCapabilities,
  type AnnotationCapability,
  type DocumentManagerCapability,
  type EmbedPdfSelectionCapability,
  type ExportCapability,
  type PluginRegistry,
} from "@/providers/pdf-viewer/embedpdf-capabilities";
import type { OpenDocumentOptions } from "@/providers/pdf-viewer/types";
import { useViewerDocumentControls } from "@/providers/pdf-viewer/use-viewer-document-controls";
import { useViewerDocuments } from "@/providers/pdf-viewer/use-viewer-documents";
import { useViewerRegistry } from "@/providers/pdf-viewer/use-viewer-registry";
import type {
  LocalBufferOpenInput,
  PdfAdapterActions,
  PdfAdapterState,
} from "./types";

type AdapterRunState = {
  currentRunToken: () => number;
  invalidate: () => void;
  isRunTokenActive: (token: number) => boolean;
};

type InFlightBackendDocumentOpen = {
  promise: Promise<string | null>;
  token: number;
};

const adapterRunStates = new WeakMap<object, AdapterRunState>();

function localPreviewOpenAbortedError(): Error {
  const error = new Error("PDF preview open was interrupted.");
  error.name = "AbortError";
  return error;
}

interface UseEmbedPdfAdapterOptions {
  apiUrl: string;
  projectId: string;
  scheduleAnnotationAutosave: (documentId: string) => void;
  syncPendingSelection: (
    capability: EmbedPdfSelectionCapability,
    documentId: string,
    hasSelection: boolean,
  ) => Promise<void>;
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
  const hydratedProjectRef = useRef<string | null>(null);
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
    hydratedProjectRef,
    isReady,
    scrollRef,
    setIsReady,
    viewerRef,
    viewportRef,
  };
  adapterRunStates.set(runtime, runState);
  return runtime;
}

export type PdfAdapterRuntime = ReturnType<typeof useEmbedPdfAdapterRuntime>;

function useBackendDocumentOpen({
  apiUrl,
  docManagerRef,
  runState,
  syncFromManager,
}: {
  apiUrl: string;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  runState: AdapterRunState;
  syncFromManager: () => void;
}) {
  const openingPromisesRef = useRef<Map<string, InFlightBackendDocumentOpen>>(
    new Map(),
  );

  const openBackendDocumentShared = useCallback(
    (document: DocumentRead, token: number): Promise<string | null> => {
      const existingOpen = openingPromisesRef.current.get(document.id);
      if (existingOpen?.token === token) {
        return existingOpen.promise;
      }

      const openPromise = (async (): Promise<string | null> => {
        const docManager = docManagerRef.current;
        if (!runState.isRunTokenActive(token)) {
          return null;
        }
        if (!docManager) {
          throw pdfViewerUnavailableError();
        }
        if (docManager.isDocumentOpen(document.id)) {
          syncFromManagerSafely(syncFromManager);
          return document.id;
        }

        let buffer: ArrayBuffer;
        try {
          buffer = await getDocumentPdfBuffer(document.id, apiUrl);
          if (!runState.isRunTokenActive(token)) {
            return null;
          }
        } catch (error) {
          if (!runState.isRunTokenActive(token)) {
            return null;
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
            return null;
          }
          logApiError("Failed to open PDF", error);
          const message = pdfOpenErrorMessage(error);
          throw pdfOpenFailedError(message);
        }

        if (!runState.isRunTokenActive(token)) {
          return null;
        }
        syncFromManagerSafely(syncFromManager);
        if (!runState.isRunTokenActive(token)) {
          return null;
        }
        return document.id;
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
    ): Promise<string | null> => {
      const token = runState.currentRunToken();
      const autoActivate = options.autoActivate ?? true;
      const docManager = docManagerRef.current;
      if (!runState.isRunTokenActive(token)) {
        return null;
      }
      if (!docManager) {
        throw pdfViewerUnavailableError();
      }
      if (docManager.isDocumentOpen(document.id)) {
        if (autoActivate) {
          docManager.setActiveDocument(document.id);
        }
        syncFromManagerSafely(syncFromManager);
        return document.id;
      }

      const viewerDocumentId = await openBackendDocumentShared(document, token);
      if (viewerDocumentId === null || !runState.isRunTokenActive(token)) {
        return null;
      }
      if (autoActivate) {
        const currentDocManager = docManagerRef.current;
        if (
          currentDocManager &&
          currentDocManager.isDocumentOpen(viewerDocumentId)
        ) {
          currentDocManager.setActiveDocument(viewerDocumentId);
          syncFromManagerSafely(syncFromManager);
        }
      }
      return viewerDocumentId;
    },
    [docManagerRef, openBackendDocumentShared, runState, syncFromManager],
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

export function useEmbedPdfAdapter(
  runtime: PdfAdapterRuntime,
  {
    apiUrl,
    projectId,
    scheduleAnnotationAutosave,
    syncPendingSelection,
  }: UseEmbedPdfAdapterOptions,
) {
  const runState = adapterRunStates.get(runtime);
  if (!runState) {
    throw new Error("PDF adapter runtime was not created by the adapter.");
  }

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
    hydratedProjectRef,
    isReady,
    openLocalPreviewDocument,
    removeClosedViewerDocument,
    resetViewerDocuments,
    restorePendingDocumentPage,
    scrollRef,
    seedDocumentCurrentPage,
    setAdapterActiveDocument,
    setIsReady,
    upsertAdapterLoadSnapshot,
    viewerDocumentsRef,
    viewerState,
    viewerStateRef,
    viewportRef,
  } = runtime;

  const {
    clearSubscriptions,
    closeViewerDocument,
    onViewerReady,
    syncFromManager,
  } = useViewerRegistry({
    annotationAutosaveRef,
    annotationRef,
    docManagerRef,
    exportRef,
    restorePendingDocumentPage,
    scheduleAnnotationAutosave,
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
    runState,
    syncFromManager,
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
          throw localPreviewOpenAbortedError();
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
          throw localPreviewOpenAbortedError();
        }
        syncFromManagerSafely(syncFromManager);
        return tempId;
      } catch (error) {
        if (!runState.isRunTokenActive(token) || !adapterHasDocument(tempId)) {
          await cleanupPreviewArtifacts(false);
          throw localPreviewOpenAbortedError();
        }
        bufferCacheRef.current.delete(tempId);
        removeClosedViewerDocument(tempId);
        syncFromManagerSafely(syncFromManager);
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
      syncFromManager,
    ],
  );

  const { activateDocument, closeDocument, isDocumentOpen } =
    useViewerDocumentControls({
      bufferCacheRef,
      closeViewerDocument,
      docManagerRef,
      setAdapterActiveDocument,
      syncFromManager,
      viewerStateRef,
    });

  const resetAdapterState = useCallback(() => {
    clearSubscriptions();
    docManagerRef.current = null;
    annotationAutosaveRef.current = null;
    exportRef.current = null;
    scrollRef.current = null;
    viewportRef.current = null;
    hydratedProjectRef.current = null;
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
    hydratedProjectRef,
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
      openBackendDocument: openBackendDocument as BackendDocumentOpenOperation,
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

  return {
    actions: adapterActions,
    onViewerReady: onViewerReady as (registry: PluginRegistry) => void,
    state: adapterState,
    syncFromManager,
  };
}
