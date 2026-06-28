import { useCallback, type RefObject } from "react";

import type { ViewerState } from "@/lib/pdf-viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { syncFromManagerSafely } from "./document-open-action-helpers";
import {
  taskToPromise,
  type DocumentManagerCapability,
} from "./embedpdf-capabilities";
import type { ClearDocumentHighlightsTarget } from "./types";
import {
  cleanupClosedViewerDocument,
  closedViewerDocumentCleanupVersion,
  recordClosedViewerDocumentCleanup,
  type ClosedViewerDocumentCleanupVersions,
} from "./viewer-close-cleanup";

interface UseViewerDocumentControlsOptions {
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  clearAnnotationAutosaveState: (documentId: string) => void;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  clearDocumentPageRestoreRuntime: (documentId: string) => void;
  closedViewerDocumentCleanupVersionsRef: RefObject<ClosedViewerDocumentCleanupVersions>;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  projectId: string;
  syncFromManager: () => void;
  syncViewerStoreRefs: () => void;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
  viewerStateRef: RefObject<ViewerState>;
}

export function useViewerDocumentControls({
  bufferCacheRef,
  clearAnnotationAutosaveState,
  clearDocumentHighlights,
  clearDocumentPageRestoreRuntime,
  closedViewerDocumentCleanupVersionsRef,
  docManagerRef,
  projectId,
  syncFromManager,
  syncViewerStoreRefs,
  viewerDocumentsRef,
  viewerStateRef,
}: UseViewerDocumentControlsOptions) {
  const activateDocument = useCallback(
    (documentId: string) => {
      const docManager = docManagerRef.current;
      if (!docManager || !docManager.isDocumentOpen(documentId)) {
        return;
      }
      docManager.setActiveDocument(documentId);
      useWorkspaceStateStore.getState().setActiveViewerDocument(documentId);
      syncViewerStoreRefs();
      syncFromManagerSafely(syncFromManager);
    },
    [docManagerRef, syncFromManager, syncViewerStoreRefs],
  );

  const closeDocument = useCallback(
    async (documentId: string) => {
      const docManager = docManagerRef.current;
      if (!docManager || !docManager.isDocumentOpen(documentId)) {
        return;
      }
      const wasViewerDocumentOpen =
        viewerStateRef.current.openDocumentIds.includes(documentId);
      const viewerDocumentsBeforeClose = viewerDocumentsRef.current;
      const cleanupVersionBeforeClose = closedViewerDocumentCleanupVersion(
        closedViewerDocumentCleanupVersionsRef.current,
        documentId,
      );
      await taskToPromise(docManager.closeDocument(documentId));
      bufferCacheRef.current.delete(documentId);

      const closeEventRanCleanup =
        closedViewerDocumentCleanupVersion(
          closedViewerDocumentCleanupVersionsRef.current,
          documentId,
        ) !== cleanupVersionBeforeClose;
      if (!wasViewerDocumentOpen || closeEventRanCleanup) {
        return;
      }

      // Adapter close events normally own cleanup; this handles external adapters
      // that close without emitting the event after the imperative close call.
      cleanupClosedViewerDocument({
        clearAnnotationAutosaveState,
        clearDocumentHighlights,
        clearDocumentPageRestoreRuntime,
        projectId,
        viewerDocumentId: documentId,
        viewerDocuments: viewerDocumentsBeforeClose,
        syncViewerStoreRefs,
      });
      recordClosedViewerDocumentCleanup(
        closedViewerDocumentCleanupVersionsRef.current,
        documentId,
      );
      syncFromManagerSafely(syncFromManager);
    },
    [
      bufferCacheRef,
      clearAnnotationAutosaveState,
      clearDocumentHighlights,
      clearDocumentPageRestoreRuntime,
      closedViewerDocumentCleanupVersionsRef,
      docManagerRef,
      projectId,
      syncFromManager,
      syncViewerStoreRefs,
      viewerDocumentsRef,
      viewerStateRef,
    ],
  );

  const isDocumentOpen = useCallback(
    (documentId: string) =>
      viewerStateRef.current.openDocumentIds.includes(documentId),
    [viewerStateRef],
  );

  return {
    activateDocument,
    closeDocument,
    isDocumentOpen,
  };
}
