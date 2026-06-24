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
  applyViewerActiveDocument,
  applyViewerClosedDocument,
  applyViewerDocumentOrder,
  createViewerDocumentFromLoadSnapshot,
  createViewerState,
  projectSelectionBackendOrLocalViewerDocumentIdForViewerId,
  upsertViewerDocument,
  type ViewerDocumentLoadSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  type AnnotationCapability,
  type DocumentManagerCapability,
  type EmbedPdfDocumentErrorEvent,
  type EmbedPdfDocumentState,
  type EmbedPdfSelectionCapability,
  type ExportCapability,
  type PluginRegistry,
} from "./embedpdf-capabilities";
import type { ClearDocumentHighlightsTarget } from "./types";

interface UseViewerRegistryOptions {
  annotationRef: RefObject<AnnotationCapability | null>;
  clearAnnotationAutosaveState: (documentId: string) => void;
  clearChatAnchorsForDocument: (documentId: string) => void;
  clearDocumentCurrentPage: (documentId: string) => void;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  clearPendingSelectionForDocument: (documentId: string) => void;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  exportRef: RefObject<ExportCapability | null>;
  handleDocumentPageChange: (documentId: string, pageNumber: number) => void;
  hydratedProjectRef: RefObject<string | null>;
  projectId: string;
  restorePendingDocumentPage: (documentId: string) => boolean;
  scheduleAnnotationAutosave: (documentId: string) => void;
  scrollRef: RefObject<ScrollCapability | null>;
  seedDocumentCurrentPage: (documentId: string | null | undefined) => void;
  selectedDocumentIdsLength: number;
  setIsReady: Dispatch<SetStateAction<boolean>>;
  setSelectedDocumentIds: (documentIds: string[]) => void;
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
  syncPendingSelection: (
    capability: EmbedPdfSelectionCapability,
    documentId: string,
    hasSelection: boolean,
  ) => Promise<void>;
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
  annotationRef,
  clearAnnotationAutosaveState,
  clearChatAnchorsForDocument,
  clearDocumentCurrentPage,
  clearDocumentHighlights,
  clearPendingSelectionForDocument,
  docManagerRef,
  exportRef,
  handleDocumentPageChange,
  hydratedProjectRef,
  projectId,
  restorePendingDocumentPage,
  scheduleAnnotationAutosave,
  scrollRef,
  seedDocumentCurrentPage,
  selectedDocumentIdsLength,
  setIsReady,
  setSelectedDocumentIds,
  setViewerState,
  syncPendingSelection,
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
    setViewerState(nextState);
    if (
      nextState.openDocumentIds.length > 0 ||
      hydratedProjectRef.current === projectId ||
      selectedDocumentIdsLength === 0
    ) {
      const resolvedIds = nextState.openDocumentIds.map((id) =>
        projectSelectionBackendOrLocalViewerDocumentIdForViewerId(nextState, id),
      );
      setSelectedDocumentIds(resolvedIds);
    }
  }, [
    docManagerRef,
    hydratedProjectRef,
    projectId,
    selectedDocumentIdsLength,
    setSelectedDocumentIds,
    setViewerState,
    viewerDocumentsRef,
  ]);

  const syncResolvedDocumentSelection = useCallback(() => {
    const docManager = docManagerRef.current;
    if (!docManager) return;

    setSelectedDocumentIds(
      docManager
        .getDocumentOrder()
        .map((id) =>
          projectSelectionBackendOrLocalViewerDocumentIdForViewerId(
            { documents: viewerDocumentsRef.current },
            id,
          ),
        ),
    );
  }, [docManagerRef, setSelectedDocumentIds, viewerDocumentsRef]);

  const registerDocumentError = useCallback(
    (event: EmbedPdfDocumentErrorEvent) => {
      setViewerState((current) =>
        upsertViewerDocument(
          current,
          createViewerDocumentFromLoadSnapshot(
            {
              id: event.documentId,
              name: current.documents[event.documentId]?.name,
              status: "error",
              error: event.message,
            },
            current.documents[event.documentId],
          ),
        ),
      );
      toast.error("Failed to load PDF", {
        description: event.message,
      });
    },
    [setViewerState],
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
          handleDocumentPageChange(event.documentId, event.pageNumber);
        },
      );
      const unsubscribeLayoutReady = scrollCapability?.onLayoutReady?.(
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
          clearPendingSelectionForDocument(documentId);
          clearDocumentHighlights({
            type: "viewer",
            viewerDocumentId: documentId,
          });
          clearAnnotationAutosaveState(documentId);
          clearDocumentCurrentPage(documentId);
          setViewerState((current) =>
            applyViewerClosedDocument(current, documentId),
          );
          clearChatAnchorsForDocument(documentId);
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
      annotationRef,
      clearAnnotationAutosaveState,
      clearChatAnchorsForDocument,
      clearDocumentCurrentPage,
      clearDocumentHighlights,
      clearPendingSelectionForDocument,
      clearSubscriptions,
      docManagerRef,
      exportRef,
      handleDocumentPageChange,
      registerDocumentError,
      restorePendingDocumentPage,
      scheduleAnnotationAutosave,
      scrollRef,
      seedDocumentCurrentPage,
      setIsReady,
      setViewerState,
      syncFromManager,
      syncPendingSelection,
      viewportRef,
    ],
  );

  return {
    clearSubscriptions,
    onViewerReady,
    syncFromManager,
    syncResolvedDocumentSelection,
  };
}
