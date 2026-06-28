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
  applyViewerDocumentOrder,
  createViewerDocumentFromLoadSnapshot,
  createViewerState,
  projectSelectionBackendOrLocalViewerDocumentIdForViewerId,
  upsertViewerDocument,
  type ViewerDocumentLoadSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import {
  readViewerCapabilities,
  type AnnotationAutosaveCapabilities,
  type AnnotationCapability,
  type DocumentManagerCapability,
  type EmbedPdfDocumentErrorEvent,
  type EmbedPdfDocumentState,
  type EmbedPdfSelectionCapability,
  type ExportCapability,
  type PluginRegistry,
} from "./embedpdf-capabilities";
import type { ClearDocumentHighlightsTarget } from "./types";
import {
  cleanupClosedViewerDocument,
  recordClosedViewerDocumentCleanup,
  type ClosedViewerDocumentCleanupVersions,
} from "./viewer-close-cleanup";

interface UseViewerRegistryOptions {
  annotationAutosaveRef: RefObject<AnnotationAutosaveCapabilities | null>;
  annotationRef: RefObject<AnnotationCapability | null>;
  clearAnnotationAutosaveState: (documentId: string) => void;
  clearDocumentPageRestoreRuntime: (documentId: string) => void;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  closedViewerDocumentCleanupVersionsRef: RefObject<ClosedViewerDocumentCleanupVersions>;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  exportRef: RefObject<ExportCapability | null>;
  handleDocumentPageChange: (documentId: string, pageNumber: number) => void;
  hydratedProjectRef: RefObject<string | null>;
  projectId: string;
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
  syncViewerStoreRefs: () => void;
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
  clearAnnotationAutosaveState,
  clearDocumentPageRestoreRuntime,
  clearDocumentHighlights,
  closedViewerDocumentCleanupVersionsRef,
  docManagerRef,
  exportRef,
  handleDocumentPageChange,
  hydratedProjectRef,
  projectId,
  restorePendingDocumentPage,
  scheduleAnnotationAutosave,
  scrollRef,
  seedDocumentCurrentPage,
  selectedDocumentIdsLengthRef,
  setIsReady,
  setSelectedDocumentIds,
  syncPendingSelection,
  syncViewerStoreRefs,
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
    useWorkspaceStateStore
      .getState()
      .replaceViewerSnapshotFromAdapter(nextState);
    syncViewerStoreRefs();
    if (
      nextState.openDocumentIds.length > 0 ||
      hydratedProjectRef.current === projectId ||
      selectedDocumentIdsLengthRef.current === 0
    ) {
      const resolvedIds = nextState.openDocumentIds.map((id) =>
        projectSelectionBackendOrLocalViewerDocumentIdForViewerId(
          nextState,
          id,
        ),
      );
      setSelectedDocumentIds(resolvedIds);
    }
  }, [
    docManagerRef,
    hydratedProjectRef,
    projectId,
    selectedDocumentIdsLengthRef,
    setSelectedDocumentIds,
    syncViewerStoreRefs,
    viewerDocumentsRef,
  ]);

  const registerDocumentError = useCallback(
    (event: EmbedPdfDocumentErrorEvent) => {
      useWorkspaceStateStore.getState().upsertViewerDocumentLoadSnapshot({
        id: event.documentId,
        name: viewerDocumentsRef.current[event.documentId]?.name,
        status: "error",
        error: event.message,
      });
      syncViewerStoreRefs();
      toast.error("Failed to load PDF", {
        description: event.message,
      });
    },
    [syncViewerStoreRefs, viewerDocumentsRef],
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
          syncFromManager();
          if (!restorePendingDocumentPage(document.id)) {
            seedDocumentCurrentPage(document.id);
          }
        }),
        docManager.onDocumentClosed((documentId) => {
          cleanupClosedViewerDocument({
            clearAnnotationAutosaveState,
            clearDocumentHighlights,
            clearDocumentPageRestoreRuntime,
            projectId,
            viewerDocumentId: documentId,
            viewerDocuments: viewerDocumentsRef.current,
            syncViewerStoreRefs,
          });
          recordClosedViewerDocumentCleanup(
            closedViewerDocumentCleanupVersionsRef.current,
            documentId,
          );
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
      closedViewerDocumentCleanupVersionsRef,
      clearSubscriptions,
      docManagerRef,
      exportRef,
      handleDocumentPageChange,
      projectId,
      registerDocumentError,
      restorePendingDocumentPage,
      scheduleAnnotationAutosave,
      scrollRef,
      seedDocumentCurrentPage,
      setIsReady,
      syncFromManager,
      syncPendingSelection,
      syncViewerStoreRefs,
      viewportRef,
    ],
  );

  return {
    clearSubscriptions,
    onViewerReady,
    syncFromManager,
  };
}
