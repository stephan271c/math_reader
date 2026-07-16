import { useCallback, type RefObject } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";

import type { PdfViewerRuntimeStore } from "./pdf-viewer-runtime-store";
import { usePageRestoreWorkaround } from "./use-page-restore-workaround";

interface UseViewerDocumentsOptions {
  scrollRef: RefObject<ScrollCapability | null>;
  store: PdfViewerRuntimeStore;
}

function hasText(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

export function useViewerDocuments({
  scrollRef,
  store,
}: UseViewerDocumentsOptions) {
  const isAdapterDocumentOpen = useCallback(
    (documentId: string) =>
      store.getSnapshot().viewerState.openDocumentIds.includes(documentId),
    [store],
  );

  const {
    clearAll: clearPageRestoreState,
    clearDocument: clearPageRestoreForDocument,
    handleDocumentLayoutReady,
    handleDocumentOpened,
    handleDocumentPageChange,
    restoreDocumentPage,
    seedDocumentCurrentPage,
    seedDocumentPageRestore,
  } = usePageRestoreWorkaround({
    isDocumentOpen: isAdapterDocumentOpen,
    scrollRef,
    setDocumentCurrentPage: store.setDocumentCurrentPage,
  });

  const removeClosedViewerDocument = useCallback(
    (viewerDocumentId: string) => {
      store.closeDocument(viewerDocumentId);
      clearPageRestoreForDocument(viewerDocumentId.trim());
    },
    [clearPageRestoreForDocument, store],
  );

  const resetViewerRuntimeState = useCallback(() => {
    clearPageRestoreState();
    store.reset();
  }, [clearPageRestoreState, store]);

  const adapterHasDocument = useCallback(
    (viewerDocumentId: string) =>
      hasText(viewerDocumentId) &&
      Boolean(
        store.getSnapshot().viewerState.documents[viewerDocumentId.trim()],
      ),
    [store],
  );

  return {
    adapterHasDocument,
    handleDocumentLayoutReady,
    handleDocumentOpened,
    handleDocumentPageChange,
    openLocalPreviewDocument: store.openLocalPreviewDocument,
    removeClosedViewerDocument,
    resetViewerDocuments: resetViewerRuntimeState,
    restoreDocumentPage,
    seedDocumentCurrentPage,
    seedDocumentPageRestore,
    setAdapterActiveDocument: store.setActiveDocument,
    syncAdapterManagerSnapshot: store.syncManagerSnapshot,
    upsertAdapterLoadSnapshot: store.upsertLoadSnapshot,
  };
}
