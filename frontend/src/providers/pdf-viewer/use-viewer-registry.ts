import {
  useCallback,
  useRef,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";
import { toast } from "sonner";

import {
  createViewerDocumentFromLoadSnapshot,
  createViewerState,
  projectSelectionBackendOrLocalViewerDocumentIdForViewerId,
  upsertViewerDocument,
  type ViewerDocumentLoadSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  applyViewerActiveDocument,
  applyViewerDocumentOrder,
} from "./viewer-runtime-state";
import {
  readViewerCapabilities,
  taskToPromise,
  type AnnotationAutosaveCapabilities,
  type AnnotationCapability,
  type DocumentManagerCapability,
  type EmbedPdfDocumentErrorEvent,
  type EmbedPdfDocumentState,
  type EmbedPdfSelectionCapability,
  type ExportCapability,
  type PluginRegistry,
} from "./embedpdf-capabilities";
import { syncFromManagerSafely } from "./document-open-action-helpers";
import type { ClearDocumentHighlightsTarget } from "./types";
import { createViewerCloseEventGate } from "./viewer-close-event-gate";
import {
  runViewerCloseCleanup,
  normalizedDocumentClose,
  type NormalizedDocumentClose,
} from "./viewer-close-cleanup";

const EMPTY_LOCAL_UPLOAD_BACKEND_DOCUMENT_IDS_REF = {
  current: {},
} satisfies RefObject<Record<string, string>>;

interface UseViewerRegistryOptions {
  annotationAutosaveRef: RefObject<AnnotationAutosaveCapabilities | null>;
  annotationRef: RefObject<AnnotationCapability | null>;
  cancelPendingSelectionRequestForDocument: (
    identity: NormalizedDocumentClose,
  ) => void;
  clearAnnotationAutosaveState: (documentId: string) => void;
  clearDocumentPageRestoreRuntime: (documentId: string) => void;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  clearLocalUploadForDocument: (identity: NormalizedDocumentClose) => void;
  clearPendingSelectionForDocument: (identity: NormalizedDocumentClose) => void;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  exportRef: RefObject<ExportCapability | null>;
  handleDocumentPageChange: (documentId: string, pageNumber: number) => void;
  hydratedProjectRef: RefObject<string | null>;
  localUploadBackendDocumentIdsRef?: RefObject<Record<string, string>>;
  projectId: string;
  removeClosedViewerDocument: (documentId: string) => void;
  commitAdapterViewerState: (next: ViewerState) => void;
  restorePendingDocumentPage: (documentId: string) => boolean;
  scheduleAnnotationAutosave: (documentId: string) => void;
  scrollRef: RefObject<ScrollCapability | null>;
  seedDocumentCurrentPage: (documentId: string | null | undefined) => void;
  selectedDocumentIdsLengthRef: RefObject<number>;
  setIsReady: Dispatch<SetStateAction<boolean>>;
  setSelectedDocumentIds: (documentIds: string[]) => void;
  syncPendingSelection: (
    capability: EmbedPdfSelectionCapability,
    documentId: string,
    hasSelection: boolean,
  ) => Promise<void>;
  upsertAdapterLoadSnapshot: (document: ViewerDocumentLoadSnapshot) => void;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
  viewportRef: RefObject<ViewportCapability | null>;
}

function toViewerDocument(
  document: EmbedPdfDocumentState,
): ViewerDocumentLoadSnapshot {
  return {
    id: document.id,
    name: document.name,
    status: document.status,
    error: document.error,
  };
}

function viewerStateFromManagerSnapshot({
  activeDocumentId,
  currentDocuments,
  documentOrder,
  openDocuments,
}: {
  activeDocumentId: string | null;
  currentDocuments: ViewerState["documents"];
  documentOrder: string[];
  openDocuments: EmbedPdfDocumentState[];
}): ViewerState {
  let nextState = applyViewerDocumentOrder(createViewerState(), documentOrder);
  nextState = applyViewerActiveDocument(nextState, activeDocumentId);

  for (const document of openDocuments) {
    nextState = upsertViewerDocument(
      nextState,
      createViewerDocumentFromLoadSnapshot(
        toViewerDocument(document),
        currentDocuments[document.id],
      ),
    );
  }

  return nextState;
}

export function useViewerRegistry({
  annotationAutosaveRef,
  annotationRef,
  cancelPendingSelectionRequestForDocument,
  clearAnnotationAutosaveState,
  clearDocumentPageRestoreRuntime,
  clearDocumentHighlights,
  clearLocalUploadForDocument,
  clearPendingSelectionForDocument,
  docManagerRef,
  exportRef,
  handleDocumentPageChange,
  hydratedProjectRef,
  localUploadBackendDocumentIdsRef = EMPTY_LOCAL_UPLOAD_BACKEND_DOCUMENT_IDS_REF,
  projectId,
  removeClosedViewerDocument,
  commitAdapterViewerState,
  restorePendingDocumentPage,
  scheduleAnnotationAutosave,
  scrollRef,
  seedDocumentCurrentPage,
  selectedDocumentIdsLengthRef,
  setIsReady,
  setSelectedDocumentIds,
  syncPendingSelection,
  upsertAdapterLoadSnapshot,
  viewerDocumentsRef,
  viewportRef,
}: UseViewerRegistryOptions) {
  const unsubscribeRef = useRef<(() => void)[]>([]);
  const closeEventGateRef = useRef<ReturnType<
    typeof createViewerCloseEventGate
  > | null>(null);
  if (!closeEventGateRef.current) {
    closeEventGateRef.current = createViewerCloseEventGate();
  }

  const clearSubscriptions = useCallback(() => {
    unsubscribeRef.current.forEach((unsubscribe) => unsubscribe());
    unsubscribeRef.current = [];
  }, []);

  const syncFromManager = useCallback(() => {
    const docManager = docManagerRef.current;
    if (!docManager) return;

    const openDocuments = docManager.getOpenDocuments();
    const nextState = viewerStateFromManagerSnapshot({
      activeDocumentId: docManager.getActiveDocumentId(),
      currentDocuments: viewerDocumentsRef.current,
      documentOrder: docManager.getDocumentOrder(),
      openDocuments,
    });
    commitAdapterViewerState(nextState);
    if (
      nextState.openDocumentIds.length > 0 ||
      hydratedProjectRef.current === projectId ||
      selectedDocumentIdsLengthRef.current === 0
    ) {
      const resolvedIds = nextState.openDocumentIds.map((id) =>
        projectSelectionBackendOrLocalViewerDocumentIdForViewerId(
          nextState,
          id,
          {
            localUploadBackendDocumentIds:
              localUploadBackendDocumentIdsRef.current,
          },
        ),
      );
      setSelectedDocumentIds(resolvedIds);
    }
  }, [
    docManagerRef,
    hydratedProjectRef,
    projectId,
    commitAdapterViewerState,
    selectedDocumentIdsLengthRef,
    setSelectedDocumentIds,
    localUploadBackendDocumentIdsRef,
    viewerDocumentsRef,
  ]);

  const registerDocumentError = useCallback(
    (event: EmbedPdfDocumentErrorEvent) => {
      upsertAdapterLoadSnapshot({
        id: event.documentId,
        name: viewerDocumentsRef.current[event.documentId]?.name,
        status: "error",
        error: event.message,
      });
      toast.error("Failed to load PDF", {
        description: event.message,
      });
    },
    [upsertAdapterLoadSnapshot, viewerDocumentsRef],
  );

  const cleanupNormalizedClose = useCallback(
    (identity: NormalizedDocumentClose) => {
      runViewerCloseCleanup({
        cancelPendingSelectionRequestForDocument,
        clearAnnotationAutosaveState,
        clearDocumentHighlights,
        clearDocumentPageRestoreRuntime,
        clearLocalUploadForDocument,
        clearPendingSelectionForDocument,
        identity,
        removeClosedViewerDocument,
      });
    },
    [
      clearAnnotationAutosaveState,
      cancelPendingSelectionRequestForDocument,
      clearDocumentHighlights,
      clearDocumentPageRestoreRuntime,
      clearLocalUploadForDocument,
      clearPendingSelectionForDocument,
      removeClosedViewerDocument,
    ],
  );

  const handleAdapterClosedDocument = useCallback(
    (documentId: string): boolean => {
      const identity = closeEventGateRef.current?.consumeAdapterClose({
        documentId,
        hasViewerDocument: Boolean(viewerDocumentsRef.current[documentId]),
        isDocumentOpen:
          docManagerRef.current?.isDocumentOpen(documentId) ?? false,
        normalizeClose: () =>
          normalizedDocumentClose({
            localUploadBackendDocumentIds:
              localUploadBackendDocumentIdsRef.current,
            viewerDocumentId: documentId,
            viewerDocuments: viewerDocumentsRef.current,
          }),
      });
      if (!identity) {
        return false;
      }
      cleanupNormalizedClose(identity);
      return true;
    },
    [
      docManagerRef,
      cleanupNormalizedClose,
      localUploadBackendDocumentIdsRef,
      viewerDocumentsRef,
    ],
  );

  const closeViewerDocument = useCallback(
    async (documentId: string): Promise<boolean> => {
      const docManager = docManagerRef.current;
      if (!docManager || !docManager.isDocumentOpen(documentId)) {
        return false;
      }

      const identity = normalizedDocumentClose({
        localUploadBackendDocumentIds: localUploadBackendDocumentIdsRef.current,
        viewerDocumentId: documentId,
        viewerDocuments: viewerDocumentsRef.current,
      });
      closeEventGateRef.current?.beginManualClose(identity);

      let closeSucceeded = false;
      try {
        await taskToPromise(docManager.closeDocument(documentId));
        closeSucceeded = true;
      } finally {
        if (!closeSucceeded) {
          closeEventGateRef.current?.cancelManualClose(identity);
        }
        const fallbackIdentity =
          closeEventGateRef.current?.completeManualCloseFallback(identity);
        if (fallbackIdentity) {
          cleanupNormalizedClose(fallbackIdentity);
          syncFromManagerSafely(syncFromManager);
        }
      }

      return true;
    },
    [
      docManagerRef,
      cleanupNormalizedClose,
      localUploadBackendDocumentIdsRef,
      syncFromManager,
      viewerDocumentsRef,
    ],
  );

  const onViewerReady = useCallback(
    (registry: PluginRegistry) => {
      clearSubscriptions();

      const viewerCapabilities = readViewerCapabilities(registry);
      if (!viewerCapabilities.ok) {
        toast.error("PDF viewer failed to initialize document manager.");
        return;
      }

      const { capabilities } = viewerCapabilities;
      const docManager = capabilities.documentManager;
      docManagerRef.current = docManager;
      setIsReady(true);

      const selectionCapability = capabilities.selection;
      annotationRef.current = capabilities.annotation;
      annotationAutosaveRef.current = capabilities.annotationAutosave;
      scrollRef.current = capabilities.scroll;
      viewportRef.current = capabilities.viewport;
      exportRef.current = capabilities.exportApi;

      const unsubscribeAnnotation =
        capabilities.annotationAutosave?.annotation.onAnnotationEvent?.(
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
      const unsubscribePageChange = capabilities.scroll?.onPageChange?.(
        (event) => {
          handleDocumentPageChange(event.documentId, event.pageNumber);
        },
      );
      const unsubscribeLayoutReady = capabilities.scroll?.onLayoutReady?.(
        (event) => {
          if (!restorePendingDocumentPage(event.documentId)) {
            handleDocumentPageChange(event.documentId, event.pageNumber);
          }
        },
      );

      unsubscribeRef.current = [
        docManager.onDocumentOpened((document) => {
          closeEventGateRef.current?.documentOpened(document.id);
          syncFromManager();
          if (!restorePendingDocumentPage(document.id)) {
            seedDocumentCurrentPage(document.id);
          }
        }),
        docManager.onDocumentClosed((documentId) => {
          handleAdapterClosedDocument(documentId);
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
      annotationAutosaveRef,
      annotationRef,
      clearAnnotationAutosaveState,
      clearDocumentPageRestoreRuntime,
      clearDocumentHighlights,
      clearLocalUploadForDocument,
      clearSubscriptions,
      docManagerRef,
      exportRef,
      handleAdapterClosedDocument,
      handleDocumentPageChange,
      projectId,
      registerDocumentError,
      removeClosedViewerDocument,
      commitAdapterViewerState,
      restorePendingDocumentPage,
      scheduleAnnotationAutosave,
      scrollRef,
      seedDocumentCurrentPage,
      setIsReady,
      syncFromManager,
      syncPendingSelection,
      upsertAdapterLoadSnapshot,
      viewportRef,
    ],
  );

  return {
    clearSubscriptions,
    closeViewerDocument,
    onViewerReady,
    syncFromManager,
  };
}
