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

export function useViewerDocuments({ scrollRef }: UseViewerDocumentsOptions) {
  const viewerDocumentsRef = useRef<ViewerState["documents"]>({});
  const pendingPageRestoreByDocumentRef = useRef<Record<string, number>>({});
  const [viewerState, setViewerStateBase] =
    useState<ViewerState>(createViewerState());
  const [currentPageByDocument, setCurrentPageByDocument] = useState<
    Record<string, number>
  >({});

  const setViewerState = useCallback((update: SetStateAction<ViewerState>) => {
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
        setDocumentCurrentPage(documentId, pageNumber);
        return true;
      } catch {
        return false;
      }
    },
    [scrollRef, setDocumentCurrentPage],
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
      delete pendingPageRestoreByDocumentRef.current[documentId];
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

      const attemptRestore = () => {
        restorePendingDocumentPage(documentId);
      };
      if (typeof window === "undefined") {
        queueMicrotask(attemptRestore);
        return;
      }
      window.requestAnimationFrame(attemptRestore);
    },
    [restorePendingDocumentPage],
  );

  const seedDocumentCurrentPage = useCallback(
    (documentId: string | null | undefined) => {
      if (!documentId) {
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
    [scrollRef, setDocumentCurrentPage],
  );

  const clearDocumentCurrentPage = useCallback((documentId: string) => {
    delete pendingPageRestoreByDocumentRef.current[documentId];
    setCurrentPageByDocument((current) => {
      const next = { ...current };
      delete next[documentId];
      return next;
    });
  }, []);

  const resetViewerDocuments = useCallback(() => {
    viewerDocumentsRef.current = {};
    pendingPageRestoreByDocumentRef.current = {};
    setCurrentPageByDocument({});
    setViewerState(createViewerState());
  }, [setViewerState]);

  return {
    clearDocumentCurrentPage,
    currentPageByDocument,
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
