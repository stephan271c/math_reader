import { useCallback, useRef, type RefObject } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";
import { toast } from "sonner";

import {
  type ViewerDocumentLoadSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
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
  type EmbedPdfSelectionCapability,
  type PluginRegistry,
} from "./embedpdf-capabilities";
import { syncFromManagerSafely } from "./pdf-open-helpers";
import type { PdfViewerManagerSnapshot } from "./pdf-viewer-runtime-store";
import type { PdfSelectionEvent } from "./types";

interface UseViewerRegistryOptions {
  annotationAutosaveRef: RefObject<AnnotationAutosaveCapabilities | null>;
  annotationRef: RefObject<AnnotationCapability | null>;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  exportRef: RefObject<ExportCapability | null>;
  flushAnnotationsBeforeClose: (documentId: string) => Promise<void>;
  handleDocumentLayoutReady: (documentId: string, pageNumber: number) => void;
  handleDocumentOpened: (documentId: string) => void;
  handleDocumentPageChange: (documentId: string, pageNumber: number) => void;
  removeClosedViewerDocument: (documentId: string) => void;
  getViewerState: () => ViewerState;
  handleAnnotationEvent: (
    event: AnnotationEvent,
    fallbackDocumentId?: string | null,
  ) => void;
  handleAnnotationReady: () => void;
  scrollRef: RefObject<ScrollCapability | null>;
  selectionRef: RefObject<EmbedPdfSelectionCapability | null>;
  seedDocumentCurrentPage: (documentId: string | null | undefined) => void;
  handleSelectionEvent: (event: PdfSelectionEvent) => void;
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
  flushAnnotationsBeforeClose,
  handleDocumentLayoutReady,
  handleDocumentOpened,
  handleDocumentPageChange,
  handleAnnotationEvent,
  handleAnnotationReady,
  removeClosedViewerDocument,
  getViewerState,
  scrollRef,
  selectionRef,
  seedDocumentCurrentPage,
  syncAdapterManagerSnapshot,
  handleSelectionEvent,
  upsertAdapterLoadSnapshot,
  viewportRef,
}: UseViewerRegistryOptions) {
  const unsubscribeRef = useRef<(() => void)[]>([]);
  const selectionUnsubscribeRef = useRef<Map<string, () => void>>(new Map());
  const selectionRevisionRef = useRef(0);

  const unregisterDocumentSelection = useCallback((documentId: string) => {
    selectionUnsubscribeRef.current.get(documentId)?.();
    selectionUnsubscribeRef.current.delete(documentId);
  }, []);

  const registerDocumentSelection = useCallback(
    (documentId: string, selection: EmbedPdfSelectionCapability) => {
      unregisterDocumentSelection(documentId);
      const scope = selection.forDocument(documentId);
      const unsubscribeChange = scope.onSelectionChange((currentSelection) => {
        const revision = ++selectionRevisionRef.current;
        handleSelectionEvent({
          type: "change",
          documentId,
          hasSelection: currentSelection !== null,
          revision,
        });
      });
      const unsubscribeEnd = scope.onEndSelection(() => {
        const revision = ++selectionRevisionRef.current;
        try {
          const formattedSelection = scope.getFormattedSelection();
          const selectedText = scope.getSelectedText().toPromise();
          handleSelectionEvent({
            type: "end",
            documentId,
            formattedSelection,
            revision,
            selectedText,
          });
        } catch {
          handleSelectionEvent({
            type: "change",
            documentId,
            hasSelection: false,
            revision,
          });
        }
      });
      selectionUnsubscribeRef.current.set(documentId, () => {
        unsubscribeEnd();
        unsubscribeChange();
      });
    },
    [handleSelectionEvent, unregisterDocumentSelection],
  );

  const clearSubscriptions = useCallback(() => {
    unsubscribeRef.current.forEach((unsubscribe) => unsubscribe());
    unsubscribeRef.current = [];
    selectionUnsubscribeRef.current.forEach((unsubscribe) => unsubscribe());
    selectionUnsubscribeRef.current.clear();
    selectionRef.current = null;
  }, [selectionRef]);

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

      try {
        await flushAnnotationsBeforeClose(documentId);
      } catch {
        // The annotation runtime already surfaced the save failure. Keep the
        // document open so the user can retry Close after the next edit/save.
        return false;
      }
      await taskToPromise(docManager.closeDocument(documentId));
      unregisterDocumentSelection(documentId);
      if (getViewerState().documents[documentId]) {
        removeClosedViewerDocument(documentId);
        syncFromManagerSafely(syncFromManager);
      }

      return true;
    },
    [
      docManagerRef,
      flushAnnotationsBeforeClose,
      getViewerState,
      removeClosedViewerDocument,
      syncFromManager,
      unregisterDocumentSelection,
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

      const selectionCapability = capabilities.selection;
      selectionRef.current = selectionCapability;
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
            if (event.type === "loaded") handleAnnotationReady();
          },
        );
      const unsubscribePageChange = capabilities.scroll?.onPageChange?.(
        (event) => {
          handleDocumentPageChange(event.documentId, event.pageNumber);
        },
      );
      const unsubscribeLayoutReady = capabilities.scroll?.onLayoutReady?.(
        (event) => {
          handleDocumentLayoutReady(event.documentId, event.pageNumber);
        },
      );

      unsubscribeRef.current = [
        docManager.onDocumentOpened((document) => {
          if (selectionCapability) {
            registerDocumentSelection(document.id, selectionCapability);
          }
          syncFromManager();
          handleDocumentOpened(document.id);
          seedDocumentCurrentPage(document.id);
        }),
        docManager.onDocumentClosed((documentId) => {
          unregisterDocumentSelection(documentId);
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
        ...(unsubscribeAnnotation ? [unsubscribeAnnotation] : []),
        ...(unsubscribePageChange ? [unsubscribePageChange] : []),
        ...(unsubscribeLayoutReady ? [unsubscribeLayoutReady] : []),
      ];

      if (selectionCapability) {
        docManager
          .getOpenDocuments()
          .forEach((document) =>
            registerDocumentSelection(document.id, selectionCapability),
          );
      }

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
      handleAnnotationReady,
      handleDocumentLayoutReady,
      handleDocumentOpened,
      handleDocumentPageChange,
      registerDocumentError,
      registerDocumentSelection,
      scrollRef,
      seedDocumentCurrentPage,
      syncFromManager,
      selectionRef,
      unregisterDocumentSelection,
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
