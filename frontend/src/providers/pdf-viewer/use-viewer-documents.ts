import {
  useCallback,
  useRef,
  useState,
  type RefObject,
  type SetStateAction,
} from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";

import { createViewerState, type ViewerState } from "@/lib/pdf-viewer-state";

interface UseViewerDocumentsOptions {
  scrollRef: RefObject<ScrollCapability | null>;
}

export function useViewerDocuments({ scrollRef }: UseViewerDocumentsOptions) {
  const viewerDocumentsRef = useRef<ViewerState["documents"]>({});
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
    setCurrentPageByDocument((current) => {
      const next = { ...current };
      delete next[documentId];
      return next;
    });
  }, []);

  const resetViewerDocuments = useCallback(() => {
    viewerDocumentsRef.current = {};
    setCurrentPageByDocument({});
    setViewerState(createViewerState());
  }, [setViewerState]);

  return {
    clearDocumentCurrentPage,
    currentPageByDocument,
    resetViewerDocuments,
    seedDocumentCurrentPage,
    setDocumentCurrentPage,
    setViewerState,
    viewerDocumentsRef,
    viewerState,
  };
}
