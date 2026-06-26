import {
  useCallback,
  useRef,
  useState,
  type RefObject,
  type SetStateAction,
} from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";

import { createViewerState, type ViewerState } from "@/lib/pdf-viewer-state";
import { isValidWorkspacePageNumber } from "@/lib/workspace-state-store";

interface UseViewerDocumentsOptions {
  scrollRef: RefObject<ScrollCapability | null>;
}

const PAGE_RESTORE_STALE_EVENT_WINDOW_MS = 1000;

export function useViewerDocuments({ scrollRef }: UseViewerDocumentsOptions) {
  const [viewerState, setViewerStateBase] = useState<ViewerState>(() =>
    createViewerState(),
  );
  const viewerDocumentsRef = useRef<ViewerState["documents"]>(
    viewerState.documents,
  );
  const pendingPageRestoreByDocumentRef = useRef<Record<string, number>>({});
  const ignoreNextPageOneByDocumentRef = useRef<Record<string, number>>({});
  const ignoreNextPageOneTimeoutByDocumentRef = useRef<Record<string, number>>(
    {},
  );
  const [currentPageByDocument, setCurrentPageByDocument] = useState<
    Record<string, number>
  >({});

  const setViewerState = useCallback((update: SetStateAction<ViewerState>) => {
    if (typeof update !== "function") {
      viewerDocumentsRef.current = update.documents;
      setViewerStateBase(update);
      return;
    }
    setViewerStateBase((current) => {
      const next = typeof update === "function" ? update(current) : update;
      viewerDocumentsRef.current = next.documents;
      return next;
    });
  }, []);

  const setDocumentCurrentPage = useCallback(
    (documentId: string, pageNumber: number) => {
      if (!Number.isInteger(pageNumber) || pageNumber < 1) {
        return;
      }
      setCurrentPageByDocument((current) =>
        current[documentId] === pageNumber
          ? current
          : { ...current, [documentId]: pageNumber },
      );
    },
    [],
  );

  const clearPageOneRestoreGuard = useCallback((documentId: string) => {
    delete ignoreNextPageOneByDocumentRef.current[documentId];
    const timeoutId = ignoreNextPageOneTimeoutByDocumentRef.current[documentId];
    if (timeoutId) {
      window.clearTimeout(timeoutId);
      delete ignoreNextPageOneTimeoutByDocumentRef.current[documentId];
    }
  }, []);

  const guardNextStalePageOneReport = useCallback(
    (documentId: string, restoredPageNumber: number) => {
      if (restoredPageNumber <= 1 || typeof window === "undefined") {
        clearPageOneRestoreGuard(documentId);
        return;
      }

      ignoreNextPageOneByDocumentRef.current[documentId] = restoredPageNumber;
      const currentTimeoutId =
        ignoreNextPageOneTimeoutByDocumentRef.current[documentId];
      if (currentTimeoutId) {
        window.clearTimeout(currentTimeoutId);
      }
      ignoreNextPageOneTimeoutByDocumentRef.current[documentId] =
        window.setTimeout(() => {
          clearPageOneRestoreGuard(documentId);
        }, PAGE_RESTORE_STALE_EVENT_WINDOW_MS);
    },
    [clearPageOneRestoreGuard],
  );

  const scrollDocumentToPage = useCallback(
    (documentId: string, pageNumber: number): boolean => {
      if (!isValidWorkspacePageNumber(pageNumber)) {
        return false;
      }
      const scroll = scrollRef.current;
      if (!scroll) {
        return false;
      }
      try {
        scroll.forDocument(documentId).scrollToPage({
          pageNumber,
          behavior: "auto",
          alignX: 50,
          alignY: 0,
        });
        guardNextStalePageOneReport(documentId, pageNumber);
        setDocumentCurrentPage(documentId, pageNumber);
        return true;
      } catch {
        return false;
      }
    },
    [guardNextStalePageOneReport, scrollRef, setDocumentCurrentPage],
  );

  const restorePendingDocumentPage = useCallback(
    (documentId: string): boolean => {
      const pageNumber = pendingPageRestoreByDocumentRef.current[documentId];
      if (!isValidWorkspacePageNumber(pageNumber)) {
        return false;
      }
      if (!scrollDocumentToPage(documentId, pageNumber)) {
        return false;
      }
      return true;
    },
    [scrollDocumentToPage],
  );

  const restoreDocumentPage = useCallback(
    (documentId: string, pageNumber: number) => {
      if (!isValidWorkspacePageNumber(pageNumber)) {
        return;
      }
      pendingPageRestoreByDocumentRef.current[documentId] = pageNumber;
      guardNextStalePageOneReport(documentId, pageNumber);
      setDocumentCurrentPage(documentId, pageNumber);

      const attemptRestore = () => {
        restorePendingDocumentPage(documentId);
      };
      if (typeof window === "undefined") {
        queueMicrotask(attemptRestore);
        return;
      }
      window.requestAnimationFrame(attemptRestore);
    },
    [
      guardNextStalePageOneReport,
      restorePendingDocumentPage,
      setDocumentCurrentPage,
    ],
  );

  const handleDocumentPageChange = useCallback(
    (documentId: string, pageNumber: number) => {
      const pendingPageNumber =
        pendingPageRestoreByDocumentRef.current[documentId];
      if (isValidWorkspacePageNumber(pendingPageNumber)) {
        if (pageNumber === pendingPageNumber) {
          delete pendingPageRestoreByDocumentRef.current[documentId];
          guardNextStalePageOneReport(documentId, pageNumber);
          setDocumentCurrentPage(documentId, pageNumber);
          return;
        }
        restorePendingDocumentPage(documentId);
        return;
      }

      const ignoredPageOneSource =
        ignoreNextPageOneByDocumentRef.current[documentId];
      if (isValidWorkspacePageNumber(ignoredPageOneSource)) {
        clearPageOneRestoreGuard(documentId);
        if (pageNumber === 1 && ignoredPageOneSource > 1) {
          return;
        }
      }

      setDocumentCurrentPage(documentId, pageNumber);
    },
    [
      clearPageOneRestoreGuard,
      guardNextStalePageOneReport,
      restorePendingDocumentPage,
      setDocumentCurrentPage,
    ],
  );

  const seedDocumentCurrentPage = useCallback(
    (documentId: string | null | undefined) => {
      if (!documentId) {
        return;
      }
      if (restorePendingDocumentPage(documentId)) {
        return;
      }
      const ignoredPageOneSource =
        ignoreNextPageOneByDocumentRef.current[documentId];
      if (isValidWorkspacePageNumber(ignoredPageOneSource)) {
        setDocumentCurrentPage(documentId, ignoredPageOneSource);
        return;
      }
      const scroll = scrollRef.current;
      if (!scroll) {
        return;
      }
      try {
        const pageNumber = scroll.forDocument(documentId).getCurrentPage();
        setDocumentCurrentPage(documentId, pageNumber);
      } catch {
        // Scroll state may not exist until the drop-in viewer finishes layout.
      }
    },
    [restorePendingDocumentPage, scrollRef, setDocumentCurrentPage],
  );

  const clearDocumentCurrentPage = useCallback(
    (documentId: string) => {
      delete pendingPageRestoreByDocumentRef.current[documentId];
      clearPageOneRestoreGuard(documentId);
      setCurrentPageByDocument((current) => {
        const next = { ...current };
        delete next[documentId];
        return next;
      });
    },
    [clearPageOneRestoreGuard],
  );

  const resetViewerDocuments = useCallback(() => {
    const emptyViewerState = createViewerState();
    viewerDocumentsRef.current = emptyViewerState.documents;
    pendingPageRestoreByDocumentRef.current = {};
    for (const timeoutId of Object.values(
      ignoreNextPageOneTimeoutByDocumentRef.current,
    )) {
      window.clearTimeout(timeoutId);
    }
    ignoreNextPageOneByDocumentRef.current = {};
    ignoreNextPageOneTimeoutByDocumentRef.current = {};
    setCurrentPageByDocument({});
    setViewerState(emptyViewerState);
  }, [setViewerState]);

  return {
    clearDocumentCurrentPage,
    currentPageByDocument,
    handleDocumentPageChange,
    resetViewerDocuments,
    restoreDocumentPage,
    restorePendingDocumentPage,
    seedDocumentCurrentPage,
    setDocumentCurrentPage,
    setViewerState,
    viewerDocumentsRef,
    viewerState,
  };
}
