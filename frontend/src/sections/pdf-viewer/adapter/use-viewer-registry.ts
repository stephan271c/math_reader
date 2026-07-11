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
  type ViewerDocumentLoadSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  readViewerCapabilities,
  taskToPromise,
  type AnnotationEvent,
  type AnnotationAutosaveCapabilities,
  type AnnotationCapability,
  type DocumentManagerCapability,
  type EmbedPdfDocumentErrorEvent,
  type EmbedPdfDocumentState,
  type ExportCapability,
  type PluginRegistry,
} from "./embedpdf-capabilities";
import { syncFromManagerSafely } from "./pdf-open-helpers";
import type { PdfViewerManagerSnapshot } from "./pdf-viewer-runtime-store";
import type { PdfSelectionChange } from "./types";

interface UseViewerRegistryOptions {
  annotationAutosaveRef: RefObject<AnnotationAutosaveCapabilities | null>;
  annotationRef: RefObject<AnnotationCapability | null>;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  exportRef: RefObject<ExportCapability | null>;
  handleDocumentPageChange: (documentId: string, pageNumber: number) => void;
  removeClosedViewerDocument: (documentId: string) => void;
  getViewerState: () => ViewerState;
  handleAnnotationEvent: (
    event: AnnotationEvent,
    fallbackDocumentId?: string | null,
  ) => void;
  restorePendingDocumentPage: (documentId: string) => boolean;
  scrollRef: RefObject<ScrollCapability | null>;
  seedDocumentCurrentPage: (documentId: string | null | undefined) => void;
  setIsReady: Dispatch<SetStateAction<boolean>>;
  syncPendingSelection: (change: PdfSelectionChange) => Promise<void>;
  syncAdapterManagerSnapshot: (snapshot: PdfViewerManagerSnapshot) => void;
  upsertAdapterLoadSnapshot: (document: ViewerDocumentLoadSnapshot) => void;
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

export function useViewerRegistry({
  annotationAutosaveRef,
  annotationRef,
  docManagerRef,
  exportRef,
  handleDocumentPageChange,
  handleAnnotationEvent,
  removeClosedViewerDocument,
  getViewerState,
  restorePendingDocumentPage,
  scrollRef,
  seedDocumentCurrentPage,
  setIsReady,
  syncAdapterManagerSnapshot,
  syncPendingSelection,
  upsertAdapterLoadSnapshot,
  viewportRef,
}: UseViewerRegistryOptions) {
  const unsubscribeRef = useRef<(() => void)[]>([]);

  const clearSubscriptions = useCallback(() => {
    unsubscribeRef.current.forEach((unsubscribe) => unsubscribe());
    unsubscribeRef.current = [];
  }, []);

  const syncFromManager = useCallback(() => {
    const docManager = docManagerRef.current;
    if (!docManager) return;

    syncAdapterManagerSnapshot({
      activeDocumentId: docManager.getActiveDocumentId(),
      documentOrder: docManager.getDocumentOrder(),
      openDocuments: docManager.getOpenDocuments().map(toViewerDocument),
    });
  }, [docManagerRef, syncAdapterManagerSnapshot]);

  const registerDocumentError = useCallback(
    (event: EmbedPdfDocumentErrorEvent) => {
      upsertAdapterLoadSnapshot({
        id: event.documentId,
        name: getViewerState().documents[event.documentId]?.name,
        status: "error",
        error: event.message,
      });
      toast.error("Failed to load PDF", {
        description: event.message,
      });
    },
    [getViewerState, upsertAdapterLoadSnapshot],
  );

  const handleAdapterClosedDocument = useCallback(
    (documentId: string): boolean => {
      if (
        !getViewerState().documents[documentId] ||
        (docManagerRef.current?.isDocumentOpen(documentId) ?? false)
      ) {
        return false;
      }

      removeClosedViewerDocument(documentId);
      return true;
    },
    [docManagerRef, getViewerState, removeClosedViewerDocument],
  );

  const closeViewerDocument = useCallback(
    async (documentId: string): Promise<boolean> => {
      const docManager = docManagerRef.current;
      if (!docManager || !docManager.isDocumentOpen(documentId)) {
        return false;
      }

      await taskToPromise(docManager.closeDocument(documentId));
      if (getViewerState().documents[documentId]) {
        removeClosedViewerDocument(documentId);
        syncFromManagerSafely(syncFromManager);
      }

      return true;
    },
    [
      docManagerRef,
      getViewerState,
      removeClosedViewerDocument,
      syncFromManager,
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
            handleAnnotationEvent(
              event,
              docManagerRef.current?.getActiveDocumentId(),
            );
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
                const hasSelection = event.selection !== null;
                void syncPendingSelection({
                  documentId: event.documentId,
                  hasSelection,
                  reader: hasSelection
                    ? {
                        getFormattedSelection: () =>
                          selectionCapability
                            .forDocument(event.documentId)
                            .getFormattedSelection(),
                        getSelectedText: () =>
                          selectionCapability
                            .forDocument(event.documentId)
                            .getSelectedText()
                            .toPromise(),
                      }
                    : null,
                });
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
      clearSubscriptions,
      docManagerRef,
      exportRef,
      handleAdapterClosedDocument,
      handleAnnotationEvent,
      handleDocumentPageChange,
      registerDocumentError,
      restorePendingDocumentPage,
      scrollRef,
      seedDocumentCurrentPage,
      setIsReady,
      syncFromManager,
      syncPendingSelection,
      viewportRef,
    ],
  );

  return {
    clearSubscriptions,
    closeViewerDocument,
    onViewerReady,
    refreshViewerStateFromManager: syncFromManager,
  };
}
