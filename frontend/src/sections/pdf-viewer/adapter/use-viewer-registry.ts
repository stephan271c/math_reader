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
  applyViewerActiveDocument,
  applyViewerDocumentOrder,
  upsertViewerDocument,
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
import type { PdfSelectionChange } from "./types";

interface UseViewerRegistryOptions {
  annotationAutosaveRef: RefObject<AnnotationAutosaveCapabilities | null>;
  annotationRef: RefObject<AnnotationCapability | null>;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  exportRef: RefObject<ExportCapability | null>;
  handleDocumentPageChange: (documentId: string, pageNumber: number) => void;
  removeClosedViewerDocument: (documentId: string) => void;
  commitAdapterViewerState: (next: ViewerState) => void;
  handleAnnotationEvent: (
    event: AnnotationEvent,
    fallbackDocumentId?: string | null,
  ) => void;
  restorePendingDocumentPage: (documentId: string) => boolean;
  scrollRef: RefObject<ScrollCapability | null>;
  seedDocumentCurrentPage: (documentId: string | null | undefined) => void;
  setIsReady: Dispatch<SetStateAction<boolean>>;
  syncPendingSelection: (change: PdfSelectionChange) => Promise<void>;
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
  docManagerRef,
  exportRef,
  handleDocumentPageChange,
  handleAnnotationEvent,
  removeClosedViewerDocument,
  commitAdapterViewerState,
  restorePendingDocumentPage,
  scrollRef,
  seedDocumentCurrentPage,
  setIsReady,
  syncPendingSelection,
  upsertAdapterLoadSnapshot,
  viewerDocumentsRef,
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

    const openDocuments = docManager.getOpenDocuments();
    const nextState = viewerStateFromManagerSnapshot({
      activeDocumentId: docManager.getActiveDocumentId(),
      currentDocuments: viewerDocumentsRef.current,
      documentOrder: docManager.getDocumentOrder(),
      openDocuments,
    });
    commitAdapterViewerState(nextState);
  }, [docManagerRef, commitAdapterViewerState, viewerDocumentsRef]);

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

  const handleAdapterClosedDocument = useCallback(
    (documentId: string): boolean => {
      if (
        !viewerDocumentsRef.current[documentId] ||
        (docManagerRef.current?.isDocumentOpen(documentId) ?? false)
      ) {
        return false;
      }

      removeClosedViewerDocument(documentId);
      return true;
    },
    [docManagerRef, removeClosedViewerDocument, viewerDocumentsRef],
  );

  const closeViewerDocument = useCallback(
    async (documentId: string): Promise<boolean> => {
      const docManager = docManagerRef.current;
      if (!docManager || !docManager.isDocumentOpen(documentId)) {
        return false;
      }

      await taskToPromise(docManager.closeDocument(documentId));
      if (viewerDocumentsRef.current[documentId]) {
        removeClosedViewerDocument(documentId);
        syncFromManagerSafely(syncFromManager);
      }

      return true;
    },
    [
      docManagerRef,
      removeClosedViewerDocument,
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
      upsertAdapterLoadSnapshot,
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
