import { useCallback, useRef, useState, type RefObject } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";

import {
  createLocalUploadViewerDocumentSnapshot,
  createViewerDocumentFromLoadSnapshot,
  createViewerState,
  applyViewerActiveDocument,
  applyViewerClosedDocument,
  applyViewerDocumentOrder,
  upsertViewerDocument,
  type ViewerDocumentLoadSnapshot,
  type ViewerDocumentSession,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { isValidWorkspacePageNumber } from "@/lib/workspace-state-store";
import { usePageRestoreWorkaround } from "./use-page-restore-workaround";

interface UseViewerDocumentsOptions {
  scrollRef: RefObject<ScrollCapability | null>;
}

export interface OpenLocalPreviewDocumentInput {
  viewerDocumentId: string;
  fileName: string;
}

function hasText(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function requireViewerDocumentId(documentId: string): string {
  if (!hasText(documentId)) {
    throw new Error("Viewer document ID is required.");
  }
  return documentId.trim();
}

function uniqueTextValues(values: unknown): string[] {
  if (!Array.isArray(values)) {
    return [];
  }
  const result: string[] = [];
  const seen = new Set<string>();
  for (const value of values) {
    if (!hasText(value)) continue;
    const trimmed = value.trim();
    if (seen.has(trimmed)) continue;
    seen.add(trimmed);
    result.push(trimmed);
  }
  return result;
}

export function useViewerDocuments({ scrollRef }: UseViewerDocumentsOptions) {
  const [viewerState, setViewerState] = useState<ViewerState>(() =>
    createViewerState(),
  );
  const [currentPageByDocument, setCurrentPageByDocument] = useState<
    Record<string, number>
  >({});
  const viewerStateRef = useRef<ViewerState>(viewerState);
  const viewerDocumentsRef = useRef<ViewerState["documents"]>(
    viewerState.documents,
  );
  const currentPageByDocumentRef = useRef<Record<string, number>>(
    currentPageByDocument,
  );

  const commitViewerState = useCallback((next: ViewerState) => {
    viewerStateRef.current = next;
    viewerDocumentsRef.current = next.documents;
    setViewerState(next);
  }, []);

  const commitCurrentPageByDocument = useCallback(
    (next: Record<string, number>) => {
      currentPageByDocumentRef.current = next;
      setCurrentPageByDocument(next);
    },
    [],
  );

  const commitAdapterViewerState = useCallback(
    (next: ViewerState) => {
      commitViewerState(next);
    },
    [commitViewerState],
  );

  const setAdapterActiveDocument = useCallback(
    (documentId: string | null) => {
      const activeDocumentId = hasText(documentId) ? documentId.trim() : null;
      commitViewerState(
        applyViewerActiveDocument(viewerStateRef.current, activeDocumentId),
      );
    },
    [commitViewerState],
  );

  const openAdapterDocumentSnapshot = useCallback(
    (document: ViewerDocumentSession, documentIds: string[]) => {
      const viewerDocumentId = requireViewerDocumentId(document.id);
      const viewerDocument =
        document.id === viewerDocumentId
          ? document
          : { ...document, id: viewerDocumentId };
      const openDocumentIds = uniqueTextValues(documentIds);
      if (!openDocumentIds.includes(viewerDocumentId)) {
        openDocumentIds.push(viewerDocumentId);
      }
      commitViewerState(
        applyViewerDocumentOrder(
          upsertViewerDocument(viewerStateRef.current, viewerDocument),
          openDocumentIds,
        ),
      );
    },
    [commitViewerState],
  );

  const upsertAdapterDocumentSnapshot = useCallback(
    (document: ViewerDocumentSession) => {
      commitViewerState(upsertViewerDocument(viewerStateRef.current, document));
    },
    [commitViewerState],
  );

  const upsertAdapterLoadSnapshot = useCallback(
    (document: ViewerDocumentLoadSnapshot) => {
      commitViewerState(
        upsertViewerDocument(
          viewerStateRef.current,
          createViewerDocumentFromLoadSnapshot(
            document,
            viewerDocumentsRef.current[document.id],
          ),
        ),
      );
    },
    [commitViewerState],
  );

  const setDocumentCurrentPage = useCallback(
    (documentId: string, pageNumber: number) => {
      const trimmedDocumentId = requireViewerDocumentId(documentId);
      if (!isValidWorkspacePageNumber(pageNumber)) {
        return;
      }
      if (currentPageByDocumentRef.current[trimmedDocumentId] === pageNumber) {
        return;
      }
      commitCurrentPageByDocument({
        ...currentPageByDocumentRef.current,
        [trimmedDocumentId]: pageNumber,
      });
    },
    [commitCurrentPageByDocument],
  );

  const isAdapterDocumentOpen = useCallback(
    (documentId: string) =>
      viewerStateRef.current.openDocumentIds.includes(documentId),
    [],
  );

  const {
    clearAll: clearPageRestoreState,
    clearDocument: clearPageRestoreForDocument,
    handleDocumentPageChange,
    restoreDocumentPage,
    restorePendingDocumentPage,
    seedDocumentCurrentPage,
  } = usePageRestoreWorkaround({
    isDocumentOpen: isAdapterDocumentOpen,
    scrollRef,
    setDocumentCurrentPage,
  });

  const clearDocumentCurrentPage = useCallback(
    (documentId: string) => {
      const trimmedDocumentId = requireViewerDocumentId(documentId);
      clearPageRestoreForDocument(trimmedDocumentId);
      if (!(trimmedDocumentId in currentPageByDocumentRef.current)) {
        return;
      }
      const next = { ...currentPageByDocumentRef.current };
      delete next[trimmedDocumentId];
      commitCurrentPageByDocument(next);
    },
    [clearPageRestoreForDocument, commitCurrentPageByDocument],
  );

  const removeClosedViewerDocument = useCallback(
    (viewerDocumentId: string) => {
      const trimmedViewerDocumentId = requireViewerDocumentId(viewerDocumentId);
      clearDocumentCurrentPage(trimmedViewerDocumentId);
      commitViewerState(
        applyViewerClosedDocument(
          viewerStateRef.current,
          trimmedViewerDocumentId,
        ),
      );
    },
    [clearDocumentCurrentPage, commitViewerState],
  );

  const openLocalPreviewDocument = useCallback(
    ({
      fileName,
      viewerDocumentId,
    }: OpenLocalPreviewDocumentInput) => {
      const trimmedViewerDocumentId = requireViewerDocumentId(viewerDocumentId);
      const documentIds = uniqueTextValues(
        viewerStateRef.current.openDocumentIds,
      );
      if (!documentIds.includes(trimmedViewerDocumentId)) {
        documentIds.push(trimmedViewerDocumentId);
      }
      commitViewerState(
        applyViewerActiveDocument(
          applyViewerDocumentOrder(
            upsertViewerDocument(
              viewerStateRef.current,
              createLocalUploadViewerDocumentSnapshot({
                viewerId: trimmedViewerDocumentId,
                name: fileName,
                status: "loading",
                error: null,
              }),
            ),
            documentIds,
          ),
          trimmedViewerDocumentId,
        ),
      );
    },
    [commitViewerState],
  );

  const markLocalPreviewOpenFailed = useCallback(
    (
      viewerDocumentId: string,
      message: string,
      fallbackName: string | undefined,
    ) => {
      const trimmedViewerDocumentId = requireViewerDocumentId(viewerDocumentId);
      if (!viewerDocumentsRef.current[trimmedViewerDocumentId]) {
        return false;
      }
      commitViewerState(
        upsertViewerDocument(
          viewerStateRef.current,
          createLocalUploadViewerDocumentSnapshot({
            viewerId: trimmedViewerDocumentId,
            name:
              viewerDocumentsRef.current[trimmedViewerDocumentId]?.name ??
              fallbackName,
            status: "error",
            error: message,
          }),
        ),
      );
      return true;
    },
    [commitViewerState],
  );

  const adapterHasDocument = useCallback(
    (viewerDocumentId: string) =>
      hasText(viewerDocumentId) &&
      Boolean(viewerDocumentsRef.current[viewerDocumentId.trim()]),
    [],
  );

  const resetViewerRuntimeState = useCallback(() => {
    const emptyViewerState = createViewerState();
    clearPageRestoreState();
    commitCurrentPageByDocument({});
    commitViewerState(emptyViewerState);
  }, [clearPageRestoreState, commitCurrentPageByDocument, commitViewerState]);

  return {
    adapterHasDocument,
    currentPageByDocument,
    handleDocumentPageChange,
    markLocalPreviewOpenFailed,
    openLocalPreviewDocument,
    openAdapterDocumentSnapshot,
    removeClosedViewerDocument,
    commitAdapterViewerState,
    resetViewerDocuments: resetViewerRuntimeState,
    restoreDocumentPage,
    restorePendingDocumentPage,
    seedDocumentCurrentPage,
    setAdapterActiveDocument,
    upsertAdapterLoadSnapshot,
    upsertAdapterDocumentSnapshot,
    currentPageByDocumentRef,
    viewerDocumentsRef,
    viewerStateRef,
    viewerState,
  };
}
