"use client";

import { useEffect, useState } from "react";

export const CHAT_ANCHOR_VISIBLE_PAGE_RANGE_MAX = 8;

export interface ChatAnchorVisiblePageRange {
  pageStart: number;
  pageEnd: number;
}

function splitIntoBoundedContiguousRanges(
  pageIndexes: readonly number[],
): ChatAnchorVisiblePageRange[] {
  const ranges: ChatAnchorVisiblePageRange[] = [];
  for (const pageIndex of pageIndexes) {
    const currentRange = ranges.at(-1);
    if (
      currentRange &&
      pageIndex === currentRange.pageEnd + 1 &&
      pageIndex - currentRange.pageStart < CHAT_ANCHOR_VISIBLE_PAGE_RANGE_MAX
    ) {
      currentRange.pageEnd = pageIndex;
    } else {
      ranges.push({ pageStart: pageIndex, pageEnd: pageIndex });
    }
  }
  return ranges;
}

export function normalizeChatAnchorVisiblePageRanges(
  visiblePageNumbers: readonly number[],
  currentPageNumber: number,
): ChatAnchorVisiblePageRange[] {
  const orderedPageIndexes = [
    ...new Set(
      visiblePageNumbers.filter(
        (pageNumber) => Number.isInteger(pageNumber) && pageNumber >= 1,
      ),
    ),
  ]
    .sort((left, right) => left - right)
    .map((pageNumber) => pageNumber - 1);
  if (orderedPageIndexes.length === 0) {
    return [];
  }

  let selectedPageIndexes = orderedPageIndexes;
  if (orderedPageIndexes.length > CHAT_ANCHOR_VISIBLE_PAGE_RANGE_MAX) {
    const currentPageIndex =
      Number.isInteger(currentPageNumber) && currentPageNumber >= 1
        ? currentPageNumber - 1
        : orderedPageIndexes[0];
    let activePageOffset = 0;
    for (let offset = 1; offset < orderedPageIndexes.length; offset += 1) {
      if (
        Math.abs(orderedPageIndexes[offset] - currentPageIndex) <
        Math.abs(orderedPageIndexes[activePageOffset] - currentPageIndex)
      ) {
        activePageOffset = offset;
      }
    }
    // With an even-sized selection, keep the active page just left of center
    // so one extra reported page remains in the forward reading direction.
    const centeredStart =
      activePageOffset -
      Math.floor((CHAT_ANCHOR_VISIBLE_PAGE_RANGE_MAX - 1) / 2);
    const selectionStart = Math.min(
      orderedPageIndexes.length - CHAT_ANCHOR_VISIBLE_PAGE_RANGE_MAX,
      Math.max(0, centeredStart),
    );
    selectedPageIndexes = orderedPageIndexes.slice(
      selectionStart,
      selectionStart + CHAT_ANCHOR_VISIBLE_PAGE_RANGE_MAX,
    );
  }

  return splitIntoBoundedContiguousRanges(selectedPageIndexes);
}

export function useVisibleChatAnchorPageRanges({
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
}): ChatAnchorVisiblePageRange[] {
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
    return [];
  }
  return normalizeChatAnchorVisiblePageRanges(
    getVisiblePageNumbers(activeViewerDocumentId),
    currentPageNumber,
  );
}
