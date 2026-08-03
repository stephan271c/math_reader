"use client";

import { useEffect, useState } from "react";

export const CHAT_ANCHOR_VISIBLE_PAGE_RANGE_MAX = 8;

export interface ChatAnchorVisiblePageRange {
  pageStart: number;
  pageEnd: number;
}

export function normalizeChatAnchorVisiblePageRange(
  visiblePageNumbers: readonly number[],
  currentPageNumber: number,
): ChatAnchorVisiblePageRange | null {
  const orderedPages = [
    ...new Set(
      visiblePageNumbers.filter(
        (pageNumber) => Number.isInteger(pageNumber) && pageNumber >= 1,
      ),
    ),
  ].sort((left, right) => left - right);
  if (orderedPages.length === 0) {
    return null;
  }

  const firstVisiblePage = orderedPages[0];
  const lastVisiblePage = orderedPages.at(-1) ?? firstVisiblePage;
  const visibleSpan = lastVisiblePage - firstVisiblePage + 1;
  if (visibleSpan <= CHAT_ANCHOR_VISIBLE_PAGE_RANGE_MAX) {
    return {
      pageStart: firstVisiblePage - 1,
      pageEnd: lastVisiblePage - 1,
    };
  }

  const activePage = Math.min(
    lastVisiblePage,
    Math.max(
      firstVisiblePage,
      Number.isInteger(currentPageNumber)
        ? currentPageNumber
        : firstVisiblePage,
    ),
  );
  const lastWindowStart =
    lastVisiblePage - CHAT_ANCHOR_VISIBLE_PAGE_RANGE_MAX + 1;
  // With an even-sized window, keep the active page just left of center so the
  // range includes one extra page in the forward reading direction.
  const centeredWindowStart =
    activePage - Math.floor((CHAT_ANCHOR_VISIBLE_PAGE_RANGE_MAX - 1) / 2);
  const windowStart = Math.min(
    lastWindowStart,
    Math.max(firstVisiblePage, centeredWindowStart),
  );

  return {
    pageStart: windowStart - 1,
    pageEnd: windowStart + CHAT_ANCHOR_VISIBLE_PAGE_RANGE_MAX - 2,
  };
}

export function useVisibleChatAnchorPageRange({
  activeViewerDocumentId,
  currentPageNumber,
  getVisiblePageNumbers,
  subscribeToPdfViewportChanges,
}: {
  activeViewerDocumentId: string | null;
  currentPageNumber: number;
  getVisiblePageNumbers: (documentId: string) => readonly number[];
  subscribeToPdfViewportChanges: (
    documentId: string,
    listener: () => void,
  ) => () => void;
}): ChatAnchorVisiblePageRange | null {
  const [, setViewportRevision] = useState(0);

  useEffect(() => {
    if (!activeViewerDocumentId) {
      return;
    }
    return subscribeToPdfViewportChanges(activeViewerDocumentId, () => {
      setViewportRevision((revision) => revision + 1);
    });
  }, [activeViewerDocumentId, subscribeToPdfViewportChanges]);

  if (!activeViewerDocumentId) {
    return null;
  }
  return normalizeChatAnchorVisiblePageRange(
    getVisiblePageNumbers(activeViewerDocumentId),
    currentPageNumber,
  );
}
